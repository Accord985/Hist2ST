"""Self-contained utilities embedded in the Colab PathFM fine-tuning notebook.

The notebook needs only the exported tensor folder, not this Python module.
"""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import uuid
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.checkpoint import checkpoint


class DiskImageTensor:
    """Read a contiguous float32 .pt tensor without loading its image storage."""
    def __init__(self, path):
        self.path = Path(path)
        meta = torch.load(self.path, map_location='meta', weights_only=True)
        if not isinstance(meta, torch.Tensor) or meta.dtype != torch.float32 or not meta.is_contiguous() or meta.storage_offset():
            raise ValueError('images.pt must contain one contiguous float32 tensor.')
        self.shape = tuple(meta.shape)
        with zipfile.ZipFile(self.path) as archive:
            records = [x for x in archive.infolist() if x.filename.endswith('/data/0')]
            if len(records) != 1 or records[0].compress_type != zipfile.ZIP_STORED:
                raise ValueError('Expected one uncompressed image storage in the .pt file.')
            record = records[0]
            if record.file_size != math.prod(self.shape) * 4:
                raise ValueError('Image storage length and tensor shape differ.')
            byteorder_names = [name for name in archive.namelist() if name.endswith('/byteorder')]
            self.dtype = '<f4' if not byteorder_names or archive.read(byteorder_names[0]).strip() == b'little' else '>f4'
            with self.path.open('rb') as handle:
                handle.seek(record.header_offset)
                header = handle.read(30)
            offset = record.header_offset + 30 + int.from_bytes(header[26:28], 'little') + int.from_bytes(header[28:30], 'little')
        self.array = np.memmap(self.path, mode='r', dtype=self.dtype, offset=offset, shape=self.shape)

    def __getitem__(self, index):
        return torch.from_numpy(np.array(self.array[index], dtype=np.float32, copy=True))

    def close(self):
        self.array._mmap.close()


def dataset_identity(folder):
    folder = Path(folder)
    required = ['images.pt', 'targets.pt', 'genes.json', 'patch_manifest.csv', 'experiment.json']
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{folder}: missing {missing}')
    description = {name: (folder / name).stat().st_size for name in required}
    for name in required[1:]:
        description[name + '_sha256'] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()


def resolve_training_input(source, archive_path, search_roots=()):
    """Find inputs in common upload layouts without scanning tensor contents."""
    source, archive_path = Path(source), Path(archive_path)
    if (source / 'experiment.json').is_file() or archive_path.is_file():
        return source, archive_path
    folders, archives = [], []
    for root in map(Path, search_roots):
        for relative in ('', 'upload', 'training_upload', 'upload/training_upload',
                         'Hist2ST', 'Hist2ST/upload', 'Hist2ST/training_upload',
                         'Hist2ST/upload/training_upload'):
            parent = root / relative
            candidate = parent / 'compact_patches_7_seed_42'
            if (candidate / 'experiment.json').is_file():
                folders.append(candidate)
            for name in ('training_upload.zip', 'upload.zip'):
                candidate_zip = parent / name
                if candidate_zip.is_file():
                    archives.append(candidate_zip)
    folders, archives = list(dict.fromkeys(folders)), list(dict.fromkeys(archives))
    if len(folders) == 1:
        return folders[0], archive_path
    if not folders and len(archives) == 1:
        return source, archives[0]
    if folders or archives:
        raise ValueError(f'Multiple training inputs found. Set SOURCE_DATA_DIR or BUNDLE_ZIP_PATH explicitly: {folders or archives}')
    raise FileNotFoundError(
        f'No training data at {source} or ZIP at {archive_path}. '
        'Set SOURCE_DATA_DIR to the compact_patches_7_seed_42 folder inside your upload folder. '
        f'Checked upload layouts under: {list(map(str, search_roots))}')


def extract_training_bundle(archive_path, destination):
    """Extract only the five required data files directly onto local Colab SSD.

    Completed members are reused after a Python-kernel restart. The archive
    remains on Drive; no second uncompressed data copy is written to Drive.
    ZipFile checks each member's CRC while it is streamed to disk.
    """
    archive_path, destination = Path(archive_path), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    folder = destination / 'compact_patches_7_seed_42'
    folder.mkdir(exist_ok=True)
    marker = destination / '.bundle_extraction.json'
    previous = json.loads(marker.read_text()) if marker.exists() else {}
    required = ['images.pt', 'targets.pt', 'genes.json', 'patch_manifest.csv', 'experiment.json']
    prefix = 'training_upload/compact_patches_7_seed_42/'
    with zipfile.ZipFile(archive_path) as archive:
        missing = [name for name in required if prefix + name not in archive.namelist()]
        if missing:
            raise ValueError(f'Upload ZIP is missing required data members: {missing}')
        planned = [(name, archive.getinfo(prefix + name)) for name in required]
        pending = []
        for name, info in planned:
            signature = {'size': info.file_size, 'crc32': info.CRC}
            target = folder / name
            if previous.get(name) == signature and target.exists() and target.stat().st_size == info.file_size:
                continue
            pending.append((name, info, signature))
        needed = sum(info.file_size for _, info, _ in pending)
        if needed + 8 * 1024**3 > shutil.disk_usage(destination).free:
            raise OSError('Insufficient local SSD space to extract the bundle plus 8 GiB for the model/checkpoints.')
        for name, info, signature in pending:
            print(f'Extracting {name}: {info.file_size / 1024**3:.2f} GiB', flush=True)
            target = folder / name
            temporary = target.with_suffix(target.suffix + '.extracting')
            read, report_at = 0, 1024**3
            with archive.open(info) as source, temporary.open('wb') as output:
                while True:
                    block = source.read(8 * 1024**2)
                    if not block:
                        break
                    output.write(block)
                    read += len(block)
                    if read >= report_at:
                        print(f'  {name}: {read / 1024**3:.1f}/{info.file_size / 1024**3:.1f} GiB', flush=True)
                        report_at += 1024**3
            if read != info.file_size:
                raise ValueError(f'Incomplete extraction: {name}')
            os.replace(temporary, target)
            previous[name] = signature
            temporary_marker = marker.with_suffix('.tmp')
            temporary_marker.write_text(json.dumps(previous, indent=2), encoding='utf-8')
            os.replace(temporary_marker, marker)
    return folder


def prepare_data_folder(source, local=None, copy_local=False):
    """Optionally stage Drive files on local Colab SSD, with no full RAM load."""
    source = Path(source)
    identity = dataset_identity(source)
    if not copy_local:
        return source, identity
    local = Path(local)
    if source.resolve() == local.resolve():
        return local, identity
    local.mkdir(parents=True, exist_ok=True)
    marker = local / 'local_copy_identity.json'
    files = ['images.pt', 'targets.pt', 'genes.json', 'patch_manifest.csv', 'experiment.json']
    previous = json.loads(marker.read_text()) if marker.exists() else {}
    reusable = previous.get('identity') == identity
    needed = sum((source / name).stat().st_size for name in files
                 if not reusable or not (local / name).exists()
                 or (local / name).stat().st_size != (source / name).stat().st_size)
    if needed + 8 * 1024**3 > shutil.disk_usage(local).free:
        raise OSError('Insufficient local space for the tensor copy plus 8 GiB for model/checkpoints. '
                      'Free disk space or set COPY_DATA_TO_LOCAL=False (Drive reads are slower).')
    for name in files:
        destination = local / name
        if reusable and destination.exists() and destination.stat().st_size == (source / name).stat().st_size:
            continue
        print(f'Copying {name}: {(source / name).stat().st_size / 1024**3:.2f} GiB', flush=True)
        temporary = destination.with_suffix(destination.suffix + '.copying')
        shutil.copyfile(source / name, temporary)
        os.replace(temporary, destination)
    if dataset_identity(local) != identity:
        raise ValueError('Local data copy did not pass metadata/size verification.')
    marker.write_text(json.dumps({'identity': identity}), encoding='utf-8')
    return local, identity


def load_export(folder):
    folder = Path(folder)
    identity = dataset_identity(folder)
    info = json.loads((folder / 'experiment.json').read_text())
    if not info.get('complete'):
        raise ValueError('The input experiment is incomplete.')
    images = DiskImageTensor(folder / 'images.pt')
    targets = torch.load(folder / 'targets.pt', map_location='cpu', weights_only=True)
    genes = json.loads((folder / 'genes.json').read_text())
    manifest = pd.read_csv(folder / 'patch_manifest.csv', dtype={'slide_id': str, 'barcode': str})
    if images.shape[1:] != (3, 224, 224) or len(images.shape) != 4:
        raise ValueError('Expected pre-normalized images with shape [N, 3, 224, 224].')
    if not isinstance(targets, torch.Tensor) or targets.ndim != 2 or targets.shape != (images.shape[0], len(genes)):
        raise ValueError('Image rows, target rows, and gene columns must agree.')
    if list(targets.shape) != info.get('targets_shape') or list(images.shape) != info.get('images_shape'):
        raise ValueError('Tensor dimensions disagree with experiment.json.')
    if len(manifest) != len(targets) or manifest['order'].tolist() != list(range(len(targets))):
        raise ValueError('patch_manifest.csv must preserve consecutive tensor row order.')
    if manifest['slide_id'].isna().any() or manifest['slide_id'].str.strip().eq('').any():
        raise ValueError('Every patch must have a nonempty slide ID.')
    if len(set(genes)) != len(genes) or not genes or not torch.isfinite(targets).all():
        raise ValueError('Gene axis must be unique/nonempty and targets finite.')
    probe = images[:min(2, images.shape[0])]
    if not torch.isfinite(probe).all():
        raise ValueError('Image probe contains nonfinite values.')
    return targets.float(), genes, manifest, info, identity


def grouped_split(manifest, train_fraction=.8, val_fraction=.1, seed=42,
                  grouping='slide', patient_map=None):
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError('Train/validation fractions must be positive and sum to less than 1.')
    slides = manifest['slide_id'].astype(str)
    if grouping == 'slide':
        groups = slides.to_numpy()
    elif grouping == 'patient':
        if patient_map is None:
            raise ValueError('Patient grouping requires a complete slide_id,patient_id CSV.')
        mapping = pd.read_csv(patient_map, dtype=str).fillna('')
        if not {'slide_id', 'patient_id'}.issubset(mapping):
            raise ValueError('Patient map requires slide_id and globally unique patient_id columns.')
        mapping = mapping[['slide_id', 'patient_id']].apply(lambda c: c.str.strip())
        if mapping.slide_id.duplicated().any():
            raise ValueError('Duplicate slide IDs in patient map.')
        by_slide = dict(zip(mapping.slide_id, mapping.patient_id))
        missing = [s for s in slides.unique() if not by_slide.get(s)]
        if missing:
            raise ValueError(f'Missing patient IDs for {len(missing)} slides; do not treat blanks as one patient.')
        groups = slides.map(by_slide).to_numpy()
    else:
        raise ValueError('grouping must be slide or patient.')
    unique = np.array(sorted(set(groups)))
    unique = np.random.default_rng(seed).permutation(unique)
    n_train, n_val = math.floor(len(unique) * train_fraction), math.floor(len(unique) * val_fraction)
    if min(n_train, n_val, len(unique) - n_train - n_val) < 1:
        raise ValueError('Too few groups for nonempty train/validation/test partitions.')
    group_sets = [set(unique[:n_train]), set(unique[n_train:n_train + n_val]), set(unique[n_train + n_val:])]
    split = {name: np.flatnonzero(np.isin(groups, list(selected)))
             for name, selected in zip(('train', 'val', 'test'), group_sets)}
    split['groups'] = groups
    return split


def prepare_targets(raw, train_indices, expression_mode, transform='auto', standardize=True):
    if transform == 'auto':
        if expression_mode == 'raw':
            transform = 'log1p'
        elif expression_mode == 'relative_log_10000':
            transform = 'identity'
        else:
            raise ValueError('Unknown source expression mode; choose TARGET_TRANSFORM explicitly.')
    if transform not in ('identity', 'log1p'):
        raise ValueError('Target transform must be auto, identity or log1p.')
    if transform == 'log1p' and (raw < 0).any():
        raise ValueError('log1p target transformation requires nonnegative values.')
    transformed = torch.log1p(raw) if transform == 'log1p' else raw.clone()
    training = transformed[torch.as_tensor(train_indices)]
    mean = training.mean(dim=0) if standardize else torch.zeros(raw.shape[1])
    scale = training.std(dim=0, correction=0) if standardize else torch.ones(raw.shape[1])
    constant = scale < 1e-6
    scale = torch.where(constant, torch.ones_like(scale), scale)
    state = {'transform': transform, 'source_expression_mode': expression_mode,
             'standardize': bool(standardize), 'mean': mean, 'scale': scale,
             'constant_training_genes': constant}
    return (transformed - mean) / scale, transformed, state


class PatchDataset(Dataset):
    def __init__(self, images_path, targets, indices):
        self.images_path = str(images_path)
        self.targets = targets
        self.indices = np.asarray(indices, dtype=np.int64)
        self._images = None

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_images'] = None
        return state

    def __getitem__(self, index):
        if self._images is None:
            self._images = DiskImageTensor(self.images_path)
        row = int(self.indices[index])
        return self._images[row], self.targets[row]


def make_loader(images_path, targets, indices, cfg, epoch=0):
    generator = torch.Generator().manual_seed(int(cfg['seed']) + epoch)
    kwargs = dict(batch_size=cfg['batch_size'], shuffle=False, num_workers=cfg['num_workers'],
                  pin_memory=torch.cuda.is_available(), generator=generator)
    if cfg['num_workers']:
        kwargs['prefetch_factor'] = 2
    return DataLoader(PatchDataset(images_path, targets, indices), **kwargs)


# %% MODEL AND OPTIMIZER
class PathFMRegressor(nn.Module):
    """Official RGB CLS features -> small MLP; train only the final N blocks.

    The frozen prefix is evaluated without an autograd graph. The trainable
    suffix remains differentiable. Non-reentrant checkpointing handles the
    initially detached prefix activations without losing parameter gradients.
    """
    def __init__(self, encoder, n_genes, unfreeze_last_n=3, hidden_dims=(256, 128),
                 dropout=.1, unfreeze_final_norm=False, checkpoint_blocks=True):
        super().__init__()
        self.encoder = encoder
        backbone = encoder.backbone
        depth = len(backbone.blocks)
        if isinstance(unfreeze_last_n, bool) or not isinstance(unfreeze_last_n, int) or not 0 <= unfreeze_last_n <= depth:
            raise ValueError(f'UNFREEZE_LAST_N must be an integer from 0 to {depth}.')
        if n_genes < 1 or not 0 <= dropout < 1 or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in hidden_dims):
            raise ValueError('Invalid MLP dimensions or dropout.')
        self.unfreeze_last_n = unfreeze_last_n
        self.prefix_depth = depth - unfreeze_last_n
        self.unfreeze_final_norm = bool(unfreeze_final_norm)
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.feature_dim = 3 * int(encoder.config.embed_dim)
        encoder.requires_grad_(False)
        for block in list(backbone.blocks)[self.prefix_depth:]:
            block.requires_grad_(True)
        backbone.norm.requires_grad_(self.unfreeze_final_norm)
        layers = []
        previous = self.feature_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(previous, width), nn.GELU(), nn.Dropout(dropout)])
            previous = width
        layers.append(nn.Linear(previous, n_genes))
        self.head = nn.Sequential(*layers)
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        # Keep frozen layers and rotary-position jitter deterministic.
        self.encoder.eval()
        for block in list(self.encoder.backbone.blocks)[self.prefix_depth:]:
            block.train(mode)
        if self.unfreeze_final_norm:
            self.encoder.backbone.norm.train(mode)
        self.head.train(mode)
        return self

    def extract_features(self, images):
        backbone = self.encoder.backbone
        batch, channels, height, width = images.shape
        if channels != 3:
            raise ValueError('PathFM requires pre-normalized RGB image tensors.')
        # Reproduce the official forward: encode R/G/B as three grayscale images.
        with torch.no_grad():
            tokens, (h, w) = backbone.prepare_tokens(images.reshape(batch * 3, 1, height, width))
            rope = backbone.rope_embed(H=h, W=w)
            for block in list(backbone.blocks)[:self.prefix_depth]:
                tokens = block(tokens, rope)
        for block in list(backbone.blocks)[self.prefix_depth:]:
            if self.training and torch.is_grad_enabled() and self.checkpoint_blocks:
                tokens = checkpoint(block, tokens, rope, use_reentrant=False)
            else:
                tokens = block(tokens, rope)
        # Frozen affine weights still allow gradients to flow into the suffix.
        tokens = backbone.norm(tokens)
        return tokens[:, 0].reshape(batch, self.feature_dim)

    def forward(self, images):
        return self.head(self.extract_features(images))


def make_optimizer(model, backbone_lr, mlp_lr, weight_decay=1e-4):
    for name, value in [('BACKBONE_LR', backbone_lr), ('MLP_LR', mlp_lr)]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be positive and finite.')
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('WEIGHT_DECAY must be nonnegative and finite.')
    backbone = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = []
    if backbone:
        groups.append({'params': backbone, 'lr': backbone_lr, 'name': 'pathfm_unfrozen'})
    groups.append({'params': list(model.head.parameters()), 'lr': mlp_lr, 'name': 'mlp'})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def choose_precision(device, requested='auto'):
    if requested not in ('auto', 'fp32', 'fp16', 'bf16'):
        raise ValueError('MIXED_PRECISION must be auto, fp32, fp16 or bf16.')
    if device.type != 'cuda':
        if requested not in ('auto', 'fp32'):
            raise ValueError('Use auto/fp32 for CPU tests.')
        return 'fp32'
    if requested == 'auto':
        return 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    if requested == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('This GPU does not support bf16; choose fp16 or auto.')
    return requested


def amp_context(device, precision):
    if device.type != 'cuda' or precision == 'fp32':
        return contextlib.nullcontext()
    return torch.autocast('cuda', dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)


def trainability_table(model):
    rows = []
    for index, block in enumerate(model.encoder.backbone.blocks):
        rows.append({'transformer_block_1based': index + 1,
                     'trainable': any(p.requires_grad for p in block.parameters()),
                     'parameters': sum(p.numel() for p in block.parameters())})
    return pd.DataFrame(rows)


# %% TRAINING AND CHECKPOINTS
def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(value, path):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def trainable_state(model):
    return {name: value.detach().cpu() for name, value in model.named_parameters() if value.requires_grad}


def restore_trainable_state(model, state):
    expected = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if set(expected) != set(state):
        raise ValueError('Checkpoint trainable layers differ from this model configuration.')
    with torch.no_grad():
        for name, parameter in expected.items():
            if parameter.shape != state[name].shape:
                raise ValueError(f'Checkpoint shape mismatch for {name}.')
            parameter.copy_(state[name])


def run_fingerprint(cfg, data_id, split, normalizer, genes):
    relevant = {key: cfg[key] for key in ('model_id', 'model_revision', 'unfreeze_last_n',
        'unfreeze_final_norm', 'hidden_dims', 'dropout', 'backbone_lr', 'mlp_lr',
        'weight_decay', 'batch_size', 'accum_steps', 'seed', 'precision', 'checkpoint_blocks')}
    relevant.update(data_identity=data_id, genes=genes,
                    target_transform=normalizer['transform'], standardize=normalizer['standardize'])
    for name in ('train', 'val', 'test'):
        relevant[name] = hashlib.sha256(np.asarray(split[name], dtype='<i8').tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()


def evaluate(model, loader, device, precision, collect=False):
    model.eval()
    squared, count, predictions, actual = 0., 0, [], []
    with torch.inference_mode():
        for images, targets in loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with amp_context(device, precision):
                predicted = model(images)
            if not torch.isfinite(predicted).all():
                raise FloatingPointError('Nonfinite validation/test predictions.')
            squared += torch.nn.functional.mse_loss(predicted.float(), targets.float(), reduction='sum').item()
            count += targets.numel()
            if collect:
                predictions.append(predicted.float().cpu())
                actual.append(targets.float().cpu())
    if count == 0:
        raise ValueError('Cannot evaluate an empty partition.')
    return squared / count, (torch.cat(predictions) if collect else None), (torch.cat(actual) if collect else None)


def fit(model, images_path, targets, split, normalizer, genes, cfg, data_id,
        run_dir, device, resume=True, max_optimizer_steps=None):
    """Resume at optimizer boundaries; validation chooses best, test stays held out.

    Saves only unfrozen PathFM parameters and MLP parameters. Reconstruct frozen
    weights from the pinned pretrained revision. No full 1.1B state is duplicated.
    """
    for key in ('batch_size', 'accum_steps', 'epochs', 'checkpoint_every', 'patience'):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    if cfg['num_workers'] < 0:
        raise ValueError('num_workers must be nonnegative.')
    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    last_path, best_path = output / 'last_checkpoint.pt', output / 'best_model.pt'
    if not resume and any(output.iterdir()):
        raise FileExistsError('Choose an empty RUN_DIR for a fresh run, or enable RESUME.')
    fingerprint = run_fingerprint(cfg, data_id, split, normalizer, genes)
    optimizer = make_optimizer(model, cfg['backbone_lr'], cfg['mlp_lr'], cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and cfg['precision'] == 'fp16'))
    progress = dict(epoch=0, next_row=0, optimizer_steps=0, overflow_skips=0,
                    epoch_squared_error=0., epoch_elements=0, best_val=None, bad_epochs=0,
                    early_stopped=False, history=[])
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        if saved['fingerprint'] != fingerprint:
            raise ValueError('Resume settings/data/split differ from the checkpoint. Restore settings or use a new RUN_DIR.')
        restore_trainable_state(model, saved['trainable_state'])
        optimizer.load_state_dict(saved['optimizer_state'])
        scaler.load_state_dict(saved['scaler_state'])
        progress = saved['progress']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng']:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        print(f'Resumed epoch {progress["epoch"] + 1}, row {progress["next_row"]}, optimizer step {progress["optimizer_steps"]}', flush=True)
    elif resume and (output / 'run_config.json').exists():
        previous = json.loads((output / 'run_config.json').read_text())
        if previous.get('fingerprint') != fingerprint:
            raise ValueError('This RUN_DIR belongs to a different run; choose a new folder.')
    atomic_json(dict(config=cfg, fingerprint=fingerprint, genes=genes, data_identity=data_id), output / 'run_config.json')
    atomic_torch_save(normalizer, output / 'target_normalizer.pt')
    np.savez(output / 'split_row_indices.npz', **{name: split[name] for name in ('train', 'val', 'test')})

    def save_last():
        atomic_torch_save(dict(format_version=1, fingerprint=fingerprint, config=cfg, genes=genes,
            target_normalizer=normalizer, trainable_state=trainable_state(model),
            optimizer_state=cpu_tree(optimizer.state_dict()), scaler_state=scaler.state_dict(),
            progress=progress, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []), last_path)

    val_loader = make_loader(images_path, targets, split['val'], cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    while progress['epoch'] < cfg['epochs'] and not progress['early_stopped']:
        epoch = progress['epoch']
        order = np.random.default_rng(cfg['seed'] + epoch).permutation(split['train'])
        cursor = progress['next_row']
        if not 0 <= cursor <= len(order):
            raise ValueError('Invalid training row cursor in checkpoint.')
        loader = make_loader(images_path, targets, order[cursor:], cfg, epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        micro_batches, window_rows = 0, 0
        for images, labels in loader:
            if micro_batches == 0:
                window_rows = min(cfg['batch_size'] * cfg['accum_steps'], len(order) - cursor)
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with amp_context(device, cfg['precision']):
                predictions = model(images)
                loss_sum = torch.nn.functional.mse_loss(predictions.float(), labels.float(), reduction='sum')
            if not torch.isfinite(loss_sum):
                raise FloatingPointError('Nonfinite training loss; resume from last checkpoint with a smaller LR/safer precision.')
            scaler.scale(loss_sum / (window_rows * len(genes))).backward()
            progress['epoch_squared_error'] += loss_sum.item()
            progress['epoch_elements'] += labels.numel()
            cursor += len(labels)
            micro_batches += 1
            if micro_batches == cfg['accum_steps'] or cursor == len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                success = scaler.get_scale() >= before
                progress['optimizer_steps'] += int(success)
                progress['overflow_skips'] += int(not success)
                optimizer.zero_grad(set_to_none=True)
                micro_batches = 0
                progress['next_row'] = cursor
                if success and progress['optimizer_steps'] % cfg['checkpoint_every'] == 0:
                    save_last()
                    print(f'Epoch {epoch + 1}: {cursor}/{len(order)} rows; optimizer step {progress["optimizer_steps"]}; checkpoint saved', flush=True)
                if max_optimizer_steps is not None and progress['optimizer_steps'] >= max_optimizer_steps:
                    save_last()
                    return dict(interrupted=True, progress=progress, fingerprint=fingerprint)
        train_loss = progress['epoch_squared_error'] / progress['epoch_elements']
        val_loss, _, _ = evaluate(model, val_loader, device, cfg['precision'])
        improved = progress['best_val'] is None or val_loss < progress['best_val']
        if improved:
            progress['best_val'], progress['bad_epochs'] = val_loss, 0
            atomic_torch_save(dict(format_version=1, fingerprint=fingerprint, config=cfg, genes=genes,
                target_normalizer=normalizer, trainable_state=trainable_state(model),
                epoch=epoch + 1, val_mse_standardized=val_loss), best_path)
        else:
            progress['bad_epochs'] += 1
        progress['history'].append(dict(epoch=epoch + 1, train_mse_standardized=train_loss,
                                        val_mse_standardized=val_loss))
        pd.DataFrame(progress['history']).to_csv(output / 'training_history.csv', index=False)
        progress.update(epoch=epoch + 1, next_row=0, epoch_squared_error=0., epoch_elements=0,
                        early_stopped=progress['bad_epochs'] >= cfg['patience'])
        save_last()
        print(f'Epoch {epoch + 1}: train MSE={train_loss:.6f}, validation MSE={val_loss:.6f}', flush=True)
    if not best_path.exists():
        raise RuntimeError('No completed validation epoch / best model is available.')
    best = torch.load(best_path, map_location='cpu', weights_only=True)
    if best['fingerprint'] != fingerprint:
        raise ValueError('Best checkpoint belongs to another run.')
    restore_trainable_state(model, best['trainable_state'])
    model.eval()
    return dict(interrupted=False, progress=progress, fingerprint=fingerprint, best_epoch=best['epoch'])


def final_test(model, images_path, targets, split, normalizer, genes, cfg, run_dir, device):
    output = Path(run_dir)
    loss, standardized_predictions, standardized_truth = evaluate(
        model, make_loader(images_path, targets, split['test'], cfg), device, cfg['precision'], collect=True)
    predictions = standardized_predictions * normalizer['scale'] + normalizer['mean']
    truth = standardized_truth * normalizer['scale'] + normalizer['mean']
    pred, actual = predictions.numpy(), truth.numpy()
    centered_p, centered_y = pred - pred.mean(axis=0), actual - actual.mean(axis=0)
    denominator = np.sqrt((centered_p**2).sum(axis=0) * (centered_y**2).sum(axis=0))
    pcc = np.divide((centered_p * centered_y).sum(axis=0), denominator,
                    out=np.full(len(genes), np.nan, dtype=np.float64), where=denominator > 0)
    errors = pred - actual
    per_gene = pd.DataFrame(dict(gene=genes, mse=(errors**2).mean(axis=0),
                                mae=np.abs(errors).mean(axis=0), pearson_r=pcc))
    per_gene.to_csv(output / 'test_per_gene_metrics.csv', index=False)
    atomic_torch_save(predictions, output / 'test_predictions_transformed.pt')
    atomic_torch_save(truth, output / 'test_targets_transformed.pt')
    np.save(output / 'test_tensor_row_indices.npy', split['test'])
    if normalizer['transform'] == 'log1p':
        atomic_torch_save(torch.expm1(predictions.clamp(max=80)).clamp_min(0), output / 'test_predictions_source_units.pt')
    else:
        atomic_torch_save(predictions, output / 'test_predictions_source_units.pt')
    finite = pcc[np.isfinite(pcc)]
    metrics = dict(test_patches=len(predictions), genes=len(genes), mse_standardized=loss,
                   mse_transformed=float((errors**2).mean()), mae_transformed=float(np.abs(errors).mean()),
                   mean_gene_pearson_r=float(finite.mean()) if len(finite) else None,
                   constant_or_undefined_pearson_genes=int((~np.isfinite(pcc)).sum()),
                   target_transform=normalizer['transform'], source_expression_mode=normalizer['source_expression_mode'])
    atomic_json(metrics, output / 'test_metrics.json')
    return metrics, per_gene
