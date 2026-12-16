"""Build the standalone Colab notebook from the tested fine-tuning utilities."""
from pathlib import Path
import nbformat


def main():
    folder = Path(__file__).resolve().parent
    sections = (folder / 'pathfm_finetune.py').read_text(encoding='utf-8').split('\n# %% ')
    data_code = sections[0]
    model_code, training_code = ['# ' + section for section in sections[1:]]
    cells = []
    md = lambda source: cells.append(nbformat.v4.new_markdown_cell(source.strip()))
    code = lambda source: cells.append(nbformat.v4.new_code_cell(source.strip()))

    md('''# Fine-tune GenBio-PathFM + a small fully connected MLP (Colab)

**Input:** the complete `compact_patches_7_seed_42` folder. **Architecture:**
normalized image → GenBio-PathFM → 4,608 final CLS features → MLP → all shared genes.
This performs end-to-end fine-tuning; there is no detached embedding export or PCA.

The key controls are **UNFREEZE_LAST_N**, **BACKBONE_LR**, and **MLP_LR**.
For example, `UNFREEZE_LAST_N = 3` updates transformer blocks **38–40** of the
40-block model, plus the MLP. Earlier blocks, patch embedding, positional tokens,
and final normalization weights remain frozen by default.

Based on `notebooks/hest_content_transformer_pipeline(JAMES).ipynb` and
`notebooks/HEST_train_from_tensors(JAMES).ipynb`: preserve tensor/gene ordering,
split by groups, evaluate held-out data, and save model/metrics. Here the image
backbone is fine-tuned instead of training only on PCA embeddings.

**Standalone:** every helper is embedded below. You do not need to clone the repo
or upload Python helper files to Colab.''')
    md('''## 1. Colab setup

1. Select **Runtime → Change runtime type → GPU**.
2. Upload `training_upload.zip` to `MyDrive/Hist1K/`, or upload the unpacked
   `training_upload/` folder there. The notebook automatically reads either layout.
   For a ZIP-only upload, first extract just this notebook and the small helper
   files to Drive using the bootstrap command in `training_upload/START_HERE.txt`.
   Open the extracted notebook with Colab. The large tensors remain in the ZIP
   until this notebook extracts them directly to local runtime SSD.
3. Run installation **before** importing Transformers. If this runtime already
   imported another Transformers version, restart it after installation.

The input folder must contain `images.pt`, `targets.pt`, `genes.json`,
`patch_manifest.csv`, and `experiment.json`. The current image tensor is about
37.5 GiB; use a Drive account and local runtime disk with enough free space.
ZIP input does not create an additional 37.5 GiB uncompressed copy on Drive.
Weights are about 4.5 GB. Training uses the current Colab CUDA PyTorch installation;
this cell deliberately does not replace PyTorch.''')
    code('''import sys, subprocess
from pathlib import Path
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    from importlib.metadata import version, PackageNotFoundError
    # Keep Colab's working CUDA torch/torchvision wheels, even if another
    # dependency's newest release would otherwise upgrade them.
    runtime_pins = ['torch==' + version('torch')]
    try:
        runtime_pins.append('torchvision==' + version('torchvision'))
    except PackageNotFoundError:
        pass
    constraint_file = Path('/content/pathfm_runtime_constraints.txt')
    constraint_file.write_text('\\n'.join(runtime_pins) + '\\n')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
        '-c', str(constraint_file),
        'transformers==4.57.1', 'accelerate>=0.26', 'safetensors',
        'pandas', 'numpy', 'matplotlib'])
else:
    print('Local mode. Install Transformers 4.57.1, accelerate, safetensors, pandas, numpy and matplotlib if needed.')''')
    md('''## 2. User configuration

`UNFREEZE_LAST_N` counts **whole transformer blocks**, not individual parameter
tensors or linear layers. `0` trains only the MLP; `40` trains all transformer
blocks while embeddings remain frozen. `UNFREEZE_FINAL_NORM` is an explicit
optional extra. The learning rates are separate AdamW parameter groups.

Defaults favor a modest GPU: one image per micro-batch, 8-step gradient
accumulation, mixed precision, and activation checkpointing of unfrozen blocks.
Increasing the number of trainable blocks increases memory substantially.

The default split is **slide-disjoint**, not verified patient-disjoint: patient
IDs are missing for many source slides. For patient-disjoint evaluation, set
`SPLIT_GROUPING='patient'` and supply a complete `slide_id,patient_id` CSV with
globally unique patient IDs. Missing IDs are rejected, never grouped as one patient.''')
    code('''UNFREEZE_LAST_N = 3
BACKBONE_LR = 1e-5
MLP_LR = 1e-3

MLP_HIDDEN_DIMS = (256, 128)
MLP_DROPOUT = 0.1
UNFREEZE_FINAL_NORM = False
CHECKPOINT_UNFROZEN_BLOCKS = True

EPOCHS = 5
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
WEIGHT_DECAY = 1e-4
MIXED_PRECISION = 'auto'  # bf16 on supported GPUs, otherwise fp16; fp32 is also available.
NUM_WORKERS = 0          # Increase to 2 only if CPU/disk loading becomes a bottleneck.
SEED = 42
TRAIN_FRACTION = 0.80
VAL_FRACTION = 0.10      # The remainder is a final, held-out test set.
SPLIT_GROUPING = 'slide'
PATIENT_MAP_CSV = None

TARGET_TRANSFORM = 'auto'  # raw export -> log1p; already log-normalized export -> identity.
STANDARDIZE_TARGETS = True  # Fit gene means/stds on TRAINING rows only.
CHECKPOINT_EVERY_OPTIMIZER_STEPS = 250
EARLY_STOP_PATIENCE = 3
RESUME = True
ALLOW_CPU = False         # True only for very small development tests; full PathFM is slow on CPU.
CHECK_GRADIENT_FLOW = True

MODEL_ID = 'genbio-ai/genbio-pathfm'
# Pinned official source/weights revision; keeps frozen weights reproducible on resume.
MODEL_REVISION = '6eab2a4ea6fbaee16e5f193187952042ebe5d3ec'

MOUNT_GOOGLE_DRIVE = True
COPY_DATA_TO_LOCAL = IN_COLAB  # Recommended: random image reads from Drive are slow.
if IN_COLAB:
    TRAINING_UPLOAD_DIR = Path('/content/drive/MyDrive/Hist1K/training_upload')
    SOURCE_DATA_DIR = TRAINING_UPLOAD_DIR / 'compact_patches_7_seed_42'
    BUNDLE_ZIP_PATH = TRAINING_UPLOAD_DIR.with_suffix('.zip')
    LOCAL_BUNDLE_DIR = Path('/content/training_upload')
    LOCAL_DATA_DIR = Path('/content/compact_patches_7_seed_42')
    OUTPUT_ROOT = Path('/content/drive/MyDrive/Hist1K/pathfm_mlp_runs')
else:
    here = Path.cwd().resolve()
    root = next((p for p in (here, *here.parents) if (p / 'JamesExperiment').is_dir()), here)
    TRAINING_UPLOAD_DIR = root / 'outputs/JamesExperiment/training_upload'
    SOURCE_DATA_DIR = TRAINING_UPLOAD_DIR / 'compact_patches_7_seed_42'
    BUNDLE_ZIP_PATH = TRAINING_UPLOAD_DIR.with_suffix('.zip')
    LOCAL_BUNDLE_DIR = root / 'data/local_training_upload'
    if not SOURCE_DATA_DIR.is_dir():
        SOURCE_DATA_DIR = root / 'outputs/JamesExperiment/compact_patches_7_seed_42'
    LOCAL_DATA_DIR = root / 'data/local_finetune_copy'
    OUTPUT_ROOT = root / 'outputs/JamesExperiment/pathfm_mlp_runs'
RUN_NAME = f'last{UNFREEZE_LAST_N}_backbone{BACKBONE_LR:g}_mlp{MLP_LR:g}'
RUN_DIR = OUTPUT_ROOT / RUN_NAME
print('Input:', SOURCE_DATA_DIR)
print('Optional single-ZIP input:', BUNDLE_ZIP_PATH)
print('Checkpoints:', RUN_DIR)''')
    code('''if IN_COLAB and MOUNT_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')''')
    md('''## 3. Disk-backed data helpers

The large image tensor is read in small batches through a read-only file map.
It is never loaded in full into RAM or GPU memory. Inputs are already RGB,
224×224 and normalized for PathFM: **do not apply ToTensor/Normalize again**.''')
    code(data_code)
    md('''## 4. Validate the folder, split groups, and prepare targets

There is no additional gene filtering. Every gene in `genes.json` is predicted
in the original column order. For the current export this is 32 genes.
Raw counts use log1p by default; training-only mean/std scaling balances losses
across genes. Validation and test rows never contribute to those statistics.
`relative_log_10000` inputs are not logged a second time.

Copying to local SSD is a one-time, bounded-memory transfer. Size and small-file
hashes identify the copy; the 37.5 GiB image file is not rehashed each session.
Treat exported tensor files as immutable.''')
    code('''random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

SOURCE_DATA_DIR, BUNDLE_ZIP_PATH = resolve_training_input(
    SOURCE_DATA_DIR, BUNDLE_ZIP_PATH,
    [Path('/content'), Path('/content/drive/MyDrive')] if IN_COLAB else [TRAINING_UPLOAD_DIR.parent])
print('Resolved data folder:', SOURCE_DATA_DIR)
print('Resolved ZIP:', BUNDLE_ZIP_PATH)
if (SOURCE_DATA_DIR / 'experiment.json').is_file():
    DATA_DIR, DATA_ID = prepare_data_folder(SOURCE_DATA_DIR, LOCAL_DATA_DIR, COPY_DATA_TO_LOCAL)
elif BUNDLE_ZIP_PATH.is_file():
    DATA_DIR = extract_training_bundle(BUNDLE_ZIP_PATH, LOCAL_BUNDLE_DIR)
    DATA_ID = dataset_identity(DATA_DIR)
else:
    raise FileNotFoundError(f'No exported data folder at {SOURCE_DATA_DIR} or upload ZIP at {BUNDLE_ZIP_PATH}.')
raw_targets, genes, manifest, export_info, checked_id = load_export(DATA_DIR)
assert DATA_ID == checked_id
split = grouped_split(manifest, TRAIN_FRACTION, VAL_FRACTION, SEED,
                      SPLIT_GROUPING, PATIENT_MAP_CSV)
targets, transformed_targets, target_normalizer = prepare_targets(
    raw_targets, split['train'], export_info['expression_mode'],
    TARGET_TRANSFORM, STANDARDIZE_TARGETS)
summary = []
for name in ('train', 'val', 'test'):
    rows = split[name]
    summary.append(dict(split=name, patches=len(rows),
                        groups=len(set(split['groups'][rows])),
                        slides=manifest.iloc[rows].slide_id.nunique()))
display(pd.DataFrame(summary))
print('Genes:', len(genes), genes)
print('Target transform:', target_normalizer['transform'])
print('Constant training genes:', int(target_normalizer['constant_training_genes'].sum()))
if SPLIT_GROUPING == 'slide':
    print('Slide-level evaluation: independence between patients across different slides is not established.')''')
    md('''## 5. Fine-tuning model helpers

The frozen prefix runs under `no_grad`; only the selected suffix builds an
autograd graph. The final normalization operation still passes gradients back
to trainable blocks even when its own weights are frozen.

The official forward treats RGB channels as three single-channel inputs and
concatenates their final CLS tokens. This notebook reproduces that operation
exactly. RoPE jitter remains in evaluation mode; no extra image augmentation is
applied. The official model does not expose built-in gradient checkpointing,
so non-reentrant checkpointing is applied explicitly to the unfrozen blocks.''')
    code(model_code)
    md('''## 6. Training, resume, and evaluation helpers

Checkpoints are written only at optimizer boundaries, including a short final
accumulation window. Mid-epoch resume restores the exact next training row,
AdamW state, AMP scaler and Torch RNG state. Epoch permutations are seeded.
The default MSE is in training-standardized target space.

`last_checkpoint.pt` resumes training; `best_model.pt` contains the learned
unfrozen weights and MLP from the best validation epoch. Frozen backbone weights
are reconstructed from the pinned Hugging Face revision, avoiding a second
4.5 GB backbone in each checkpoint. Changing batch size, unfreezing, learning
rates, target processing, split or mixed precision requires a new RUN_DIR.
Changing EPOCHS to extend a run is allowed. Early stopping is retained on resume.''')
    code(training_code)
    md('''## 7. Load GenBio-PathFM and inspect trainable layers

The first run downloads pretrained weights and the pinned custom model code.
If access requires authentication, use the commented private Hugging Face login
prompt. The source was checked against the
[official model implementation](https://huggingface.co/genbio-ai/genbio-pathfm/blob/6eab2a4ea6fbaee16e5f193187952042ebe5d3ec/modeling_genbio_pathfm.py).
The [model card](https://huggingface.co/genbio-ai/genbio-pathfm) documents the
4608-dimensional output and the preprocessing used by the exported images.''')
    code('''device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type != 'cuda' and not ALLOW_CPU:
    raise RuntimeError('Select a GPU runtime in Colab before loading the full PathFM model.')
precision = choose_precision(device, MIXED_PRECISION)
if not RESUME and RUN_DIR.exists() and any(RUN_DIR.iterdir()):
    raise FileExistsError('Use an empty RUN_DIR for a fresh run or set RESUME=True.')

# from huggingface_hub import login
# login()  # Private prompt; never put tokens in notebook source.
from transformers import AutoModel
encoder, loading_info = AutoModel.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True,
    use_safetensors=True, torch_dtype=torch.float32, low_cpu_mem_usage=True,
    output_loading_info=True,
)
if loading_info.get('missing_keys') or loading_info.get('mismatched_keys') or loading_info.get('error_msgs'):
    raise RuntimeError('The pretrained model did not load completely: ' + str(loading_info))
model = PathFMRegressor(
    encoder, len(genes), unfreeze_last_n=UNFREEZE_LAST_N,
    hidden_dims=MLP_HIDDEN_DIMS, dropout=MLP_DROPOUT,
    unfreeze_final_norm=UNFREEZE_FINAL_NORM,
    checkpoint_blocks=CHECKPOINT_UNFROZEN_BLOCKS,
).to(device)
display(trainability_table(model))
print('Final PathFM feature dimension:', model.feature_dim)
print('Trainable PathFM parameters:', format(sum(p.numel() for p in model.encoder.parameters() if p.requires_grad), ','))
print('MLP parameters:', format(sum(p.numel() for p in model.head.parameters()), ','))
print('Learning rates: PathFM =', BACKBONE_LR, '| MLP =', MLP_LR)
print('Device:', device, '| mixed precision:', precision)
print(model.head)
cfg = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
           unfreeze_last_n=UNFREEZE_LAST_N, unfreeze_final_norm=UNFREEZE_FINAL_NORM,
           hidden_dims=list(MLP_HIDDEN_DIMS), dropout=MLP_DROPOUT,
           backbone_lr=BACKBONE_LR, mlp_lr=MLP_LR, weight_decay=WEIGHT_DECAY,
           batch_size=BATCH_SIZE, accum_steps=GRAD_ACCUM_STEPS,
           seed=SEED, precision=precision, checkpoint_blocks=CHECKPOINT_UNFROZEN_BLOCKS,
           epochs=EPOCHS, checkpoint_every=CHECKPOINT_EVERY_OPTIMIZER_STEPS,
           patience=EARLY_STOP_PATIENCE, num_workers=NUM_WORKERS,
           split_grouping=SPLIT_GROUPING, train_fraction=TRAIN_FRACTION, val_fraction=VAL_FRACTION)
if device.type == 'cuda':
    print('GPU:', torch.cuda.get_device_name(), '| allocated GiB:', torch.cuda.memory_allocated() / 1024**3)''')
    md('''## 8. Verify gradient flow before the long run

This performs one backward pass without changing any weights. It checks that
the MLP and selected backbone blocks receive gradients, while frozen weights do
not. It then releases gradients. Training starts from the original weights.''')
    code('''if CHECK_GRADIENT_FLOW:
    reader = DiskImageTensor(DATA_DIR / 'images.pt')
    row = int(split['train'][0])
    xb, yb = reader[row].unsqueeze(0).to(device), targets[row].unsqueeze(0).to(device)
    reader.close()
    model.train()
    probe_scaler = torch.amp.GradScaler('cuda', enabled=(precision == 'fp16' and device.type == 'cuda'))
    with amp_context(device, precision):
        predicted = model(xb)
        probe_loss = torch.nn.functional.mse_loss(predicted.float(), yb.float())
    assert torch.isfinite(probe_loss), 'Nonfinite forward-pass loss.'
    probe_scaler.scale(probe_loss).backward()
    assert any(p.grad is not None for p in model.head.parameters())
    assert all(p.grad is None for p in model.encoder.parameters() if not p.requires_grad)
    if UNFREEZE_LAST_N:
        assert any(p.grad is not None for p in model.encoder.backbone.blocks[-1].parameters())
    print('Gradient-flow check passed. Prediction shape:', tuple(predicted.shape))
    model.zero_grad(set_to_none=True)
    del xb, yb, predicted, probe_loss, probe_scaler
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    torch.manual_seed(SEED)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(SEED)''')
    md('''## 9. Fine-tune / resume

Validation selects the best epoch; the test split is not used for optimization
or early stopping. Checkpoints and history are kept in RUN_DIR on Drive.
If disconnected, rerun the notebook with the same paths/settings and RESUME=True.
Keep the checkpoint files and the unchanged exported input folder.

This is a 1.1B-parameter model: freezing layers saves gradient/optimizer memory,
but every image still needs a full backbone forward pass. Full-cohort training
can exceed a single Colab session. If CUDA runs out of memory, use batch size 1,
reduce UNFREEZE_LAST_N, or choose a larger GPU, then start a new run configuration.''')
    code('''result = fit(model, DATA_DIR / 'images.pt', targets, split, target_normalizer,
             genes, cfg, DATA_ID, RUN_DIR, device, resume=RESUME)
assert not result['interrupted']
split_frame = manifest.copy()
split_frame['split'] = ''
split_frame['group_id'] = split['groups']
for name in ('train', 'val', 'test'):
    split_frame.loc[split[name], 'split'] = name
split_frame.to_csv(RUN_DIR / 'split_manifest.csv', index=False)
(RUN_DIR / 'genes.json').write_text(json.dumps(genes, indent=2), encoding='utf-8')
display(pd.DataFrame(result['progress']['history']))
print('Best validation epoch:', result['best_epoch'])
print('Learned weights saved in:', RUN_DIR / 'best_model.pt')''')
    md('''## 10. Learning curves and final held-out test

The model now holds the **best validation** weights. Reported gene MSE/MAE and
Pearson correlations use de-standardized transformed expression (log1p counts
for this raw export). The standardized MSE is also reported separately.
Pearson correlation is undefined for constant genes and saved as a blank in CSV;
those genes do not enter the mean correlation. No test metric is used to train.''')
    code('''import matplotlib.pyplot as plt
history = pd.DataFrame(result['progress']['history'])
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(history.epoch, history.train_mse_standardized, label='Train')
ax.plot(history.epoch, history.val_mse_standardized, label='Validation')
ax.set(xlabel='Epoch', ylabel='MSE in standardized target space', title='PathFM + MLP fine-tuning')
ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
fig.savefig(RUN_DIR / 'learning_curves.png', dpi=160)
plt.show()

test_metrics, per_gene = final_test(model, DATA_DIR / 'images.pt', targets, split,
                                   target_normalizer, genes, cfg, RUN_DIR, device)
display(pd.Series(test_metrics, name='Held-out test'))
display(per_gene)
display(split_frame.loc[split['test'], ['order', 'slide_id', 'patch_name']].head())''')
    md('''## 11. Prediction from a saved best checkpoint

In a new runtime, run setup/definitions/data/model-loading cells, then this cell
without running training. The checkpoint records the pinned model revision,
trainable-layer configuration, MLP dimensions, target transform and gene order.
Use matching model settings before restoring weights. No normalization is
reapplied to the input image. Source-unit predictions use expm1 and a nonnegative
clip when the target transform was log1p; identity predictions stay in source units.''')
    code('''best = torch.load(RUN_DIR / 'best_model.pt', map_location='cpu', weights_only=True)
assert best['config']['model_id'] == MODEL_ID and best['config']['model_revision'] == MODEL_REVISION
assert best['genes'] == genes
restore_trainable_state(model, best['trainable_state'])
model.eval()
normalizer = best['target_normalizer']
reader = DiskImageTensor(DATA_DIR / 'images.pt')
example_row = int(split['test'][0])
image_batch = reader[example_row].unsqueeze(0).to(device)
reader.close()
with torch.inference_mode(), amp_context(device, precision):
    standardized = model(image_batch).float().cpu()
transformed = standardized * normalizer['scale'] + normalizer['mean']
source_units = (torch.expm1(transformed.clamp(max=80)).clamp_min(0)
                if normalizer['transform'] == 'log1p' else transformed)
display(pd.DataFrame({'gene': genes,
                      'prediction_source_units': source_units[0].numpy(),
                      'observed_source_units': raw_targets[example_row].numpy()}))
print('Source slide / patch:', manifest.iloc[example_row][['slide_id', 'patch_name']].to_dict())
print('Outputs:', RUN_DIR)''')
    md('''### Saved artifacts

- `last_checkpoint.pt`: exact optimizer-boundary training resume state.
- `best_model.pt`: unfrozen PathFM weights + MLP, pinned base-model configuration,
  target normalizer and ordered genes. Frozen pretrained weights are not duplicated.
- `run_config.json`, `target_normalizer.pt`, `split_row_indices.npz`.
- `training_history.csv`, `learning_curves.png`, `split_manifest.csv`, `genes.json`.
- `test_metrics.json`, `test_per_gene_metrics.csv`.
- `test_predictions_transformed.pt`, `test_targets_transformed.pt`,
  `test_predictions_source_units.pt`, `test_tensor_row_indices.npy`.

The current input tensor predicts the 32 genes shared across all source panels;
this notebook does not recover genes that were excluded before export.''')
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
        'language_info': {'name': 'python'},
        'colab': {'name': 'finetune_pathfm_mlp_colab(JAMES).ipynb', 'provenance': []},
        'accelerator': 'GPU',
    })
    destination = folder / 'finetune_pathfm_mlp_colab(JAMES).ipynb'
    nbformat.validate(notebook)
    nbformat.write(notebook, destination)
    print(destination)


if __name__ == '__main__':
    main()
