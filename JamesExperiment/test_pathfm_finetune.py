"""CPU tests for end-to-end gradients, grouped splits, LR groups, and resume."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

from .pathfm_finetune import (DiskImageTensor, PathFMRegressor, fit, grouped_split,
                             make_optimizer, prepare_targets, trainable_state, final_test)


class ToyBlock(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.linear = nn.Linear(width, width)

    def forward(self, tokens, rope=None):
        return tokens + torch.tanh(self.linear(tokens + tokens.mean(dim=1, keepdim=True)))


class ToyRope(nn.Module):
    def forward(self, *, H, W):
        return None


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(1, 8)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.rope_embed = ToyRope()
        self.blocks = nn.ModuleList([ToyBlock() for _ in range(5)])
        self.norm = nn.LayerNorm(8)

    def prepare_tokens(self, images):
        patch = self.patch_embed(images.mean(dim=(2, 3))).unsqueeze(1)
        return torch.cat([self.cls_token.expand(len(images), -1, -1), patch], dim=1), (1, 1)


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(embed_dim=8)
        self.backbone = ToyBackbone()

    def forward(self, images):
        batch, _, height, width = images.shape
        tokens, (h, w) = self.backbone.prepare_tokens(images.reshape(batch * 3, 1, height, width))
        for block in self.backbone.blocks:
            tokens = block(tokens, None)
        return self.backbone.norm(tokens)[:, 0].reshape(batch, 24)


def make_toy(dropout=.2):
    torch.manual_seed(123)
    return PathFMRegressor(ToyEncoder(), 3, 2, (8,), dropout=dropout, checkpoint_blocks=True)


class FineTuneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_last_blocks_receive_gradients_only_and_features_match(self):
        model = make_toy()
        images = torch.randn(2, 3, 224, 224)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model.extract_features(images), model.encoder(images))
        frozen_before = {name: p.clone() for name, p in model.encoder.named_parameters() if not p.requires_grad}
        model.train()
        optimizer = make_optimizer(model, 1e-4, 1e-2)
        self.assertEqual([group['lr'] for group in optimizer.param_groups], [1e-4, 1e-2])
        model(images).square().mean().backward()
        for i, block in enumerate(model.encoder.backbone.blocks):
            self.assertEqual(any(p.grad is not None for p in block.parameters()), i >= 3)
            self.assertEqual(block.training, i >= 3)
        self.assertTrue(any(p.grad is not None for p in model.head.parameters()))
        optimizer.step()
        for name, parameter in model.encoder.named_parameters():
            if name in frozen_before:
                torch.testing.assert_close(parameter, frozen_before[name], rtol=0, atol=0)
        self.assertFalse(model.encoder.backbone.rope_embed.training)

    def test_zero_unfrozen_and_invalid_counts(self):
        model = PathFMRegressor(ToyEncoder(), 3, 0, (8,))
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        self.assertEqual(len(make_optimizer(model, 1e-5, 1e-3).param_groups), 1)
        for value in (-1, 6, True, 2.5):
            with self.assertRaises(ValueError):
                PathFMRegressor(ToyEncoder(), 3, value)

    def test_group_splits_and_training_only_target_statistics(self):
        frame = pd.DataFrame({'slide_id': np.repeat([f'S{i}' for i in range(10)], 2)})
        split = grouped_split(frame, .6, .2, 42)
        sets = [set(frame.iloc[split[name]].slide_id) for name in ('train', 'val', 'test')]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        raw = torch.tensor([[0., 4.], [2., 4.], [1000., 4000.]])
        standardized, transformed, state = prepare_targets(raw, [0, 1], 'raw')
        torch.testing.assert_close(state['mean'], torch.log1p(raw[:2]).mean(0))
        self.assertEqual(state['scale'][1], 1)
        with self.assertRaises(ValueError):
            grouped_split(frame, grouping='patient')

    def test_disk_batch_reader(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'images.pt'
            original = torch.arange(72, dtype=torch.float32).reshape(2, 3, 3, 4)
            torch.save(original, path)
            reader = DiskImageTensor(path)
            torch.testing.assert_close(reader[1], original[1])
            reader[0].zero_()
            torch.testing.assert_close(reader[0], original[0])
            reader.close()

    def test_optimizer_boundary_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            torch.manual_seed(4)
            images_path = root / 'images.pt'
            torch.save(torch.randn(10, 3, 224, 224), images_path)
            raw = torch.rand(10, 3) * 5
            split = dict(train=np.arange(6), val=np.arange(6, 8), test=np.arange(8, 10))
            targets, _, normalizer = prepare_targets(raw, split['train'], 'raw')
            cfg = dict(model_id='toy', model_revision='test', unfreeze_last_n=2,
                       unfreeze_final_norm=False, hidden_dims=[8], dropout=.2,
                       backbone_lr=.001, mlp_lr=.01, weight_decay=0., batch_size=2,
                       accum_steps=2, seed=42, precision='fp32', checkpoint_blocks=True,
                       epochs=2, checkpoint_every=1, patience=5, num_workers=0)
            genes = ['A', 'B', 'C']
            device = torch.device('cpu')
            uninterrupted = make_toy()
            fit(uninterrupted, images_path, targets, split, normalizer, genes,
                cfg, 'same_data', root / 'full', device)
            partial = make_toy()
            result = fit(partial, images_path, targets, split, normalizer, genes,
                         cfg, 'same_data', root / 'resume', device, max_optimizer_steps=1)
            self.assertTrue(result['interrupted'])
            self.assertEqual(result['progress']['next_row'], 4)
            resumed = make_toy()
            fit(resumed, images_path, targets, split, normalizer, genes,
                cfg, 'same_data', root / 'resume', device)
            for name, value in trainable_state(uninterrupted).items():
                torch.testing.assert_close(value, trainable_state(resumed)[name], rtol=1e-6, atol=1e-7)
            metrics, per_gene = final_test(resumed, images_path, targets, split, normalizer,
                                           genes, cfg, root / 'resume', device)
            self.assertEqual(metrics['test_patches'], 2)
            self.assertEqual(per_gene.gene.tolist(), genes)
            self.assertTrue((root / 'resume' / 'test_predictions_source_units.pt').exists())


if __name__ == '__main__':
    unittest.main()
