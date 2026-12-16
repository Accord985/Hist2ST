"""Build the minimum self-contained Colab upload ZIP without duplicating tensors."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/JamesExperiment'
FOLDER = BASE / 'training_upload'
DATA = FOLDER / 'compact_patches_7_seed_42'
REQUIRED = ['images.pt', 'targets.pt', 'genes.json', 'patch_manifest.csv', 'experiment.json']
NOTEBOOK = 'finetune_pathfm_mlp_colab(JAMES).ipynb'
START = '''Upload training_upload.zip to Google Drive: MyDrive/Hist2ST/

In a blank Google Colab notebook, run this bootstrap cell:

from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import zipfile
base = Path('/content/drive/MyDrive/Hist2ST')
with zipfile.ZipFile(base / 'training_upload.zip') as archive:
    for name in ['finetune_pathfm_mlp_colab(JAMES).ipynb',
                 'pathfm_finetune.py', 'requirements.txt', 'START_HERE.txt']:
        archive.extract('training_upload/' + name, base)

Open MyDrive/Hist2ST/training_upload/finetune_pathfm_mlp_colab(JAMES).ipynb
with Google Colaboratory. Select a GPU runtime and Run all.
The notebook extracts only the required tensors/metadata directly from your ZIP
to the Colab local SSD. Keep the ZIP at the path above. No separate data upload
or uncompressed data copy on Drive is necessary.

Configure UNFREEZE_LAST_N, BACKBONE_LR, MLP_LR and other settings in the notebook.
Training results/checkpoints: MyDrive/Hist2ST/pathfm_mlp_runs/
The notebook embeds its helpers; pathfm_finetune.py is included for direct reuse.
Colab already supplies CUDA torch/torchvision; the installer preserves those.
An unpacked training_upload folder works too, using the same Drive parent path.
'''


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED:
        source = BASE / 'compact_patches_7_seed_42' / name
        target = DATA / name
        if target.exists():
            if not os.path.samefile(source, target):
                raise FileExistsError(f'Refusing to replace unrelated file: {target}')
        else:
            os.link(source, target)
    for name in [NOTEBOOK, 'pathfm_finetune.py']:
        shutil.copy2(ROOT / 'JamesExperiment' / name, FOLDER / name)
    (FOLDER / 'requirements.txt').write_text(
        '# Colab supplies CUDA torch and torchvision; preserve those installations.\n'
        'transformers==4.57.1\naccelerate>=0.26\nsafetensors\nnumpy\npandas\nmatplotlib\n', encoding='utf-8')
    (FOLDER / 'START_HERE.txt').write_text(START, encoding='utf-8')
    archive_path = BASE / 'training_upload.zip'
    if archive_path.exists():
        raise FileExistsError(f'Archive already exists: {archive_path}')
    partial = archive_path.with_suffix('.zip.partial')
    files = [DATA / name for name in REQUIRED] + [FOLDER / name for name in
             [NOTEBOOK, 'pathfm_finetune.py', 'requirements.txt', 'START_HERE.txt']]
    required_space = sum(p.stat().st_size for p in files)
    if shutil.disk_usage(BASE).free < required_space + 1024**3:
        raise OSError('Insufficient space for worst-case ZIP size plus 1 GiB.')
    manifest = {}
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as archive:
        for path in files:
            member = 'training_upload/' + path.relative_to(FOLDER).as_posix()
            size = path.stat().st_size
            digest, crc, copied = hashlib.sha256(), 0, 0
            last_report = time.monotonic()
            print(f'Packing {path.name}: {size / 1024**3:.3f} GiB', flush=True)
            with path.open('rb') as source, archive.open(member, 'w', force_zip64=True) as output:
                while block := source.read(8 * 1024**2):
                    output.write(block)
                    digest.update(block)
                    crc = zlib.crc32(block, crc)
                    copied += len(block)
                    if time.monotonic() - last_report >= 10:
                        print(f'  {path.name}: {copied / 1024**3:.2f}/{size / 1024**3:.2f} GiB', flush=True)
                        last_report = time.monotonic()
            if copied != size or path.stat().st_size != size:
                raise RuntimeError(f'Source changed during packaging: {path}')
            manifest[member] = {'bytes': size, 'sha256': digest.hexdigest(), 'crc32': crc}
        archive.writestr('training_upload/bundle_manifest.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(partial) as archive:
        assert len(archive.namelist()) == len(files) + 1
        for member, info in manifest.items():
            entry = archive.getinfo(member)
            assert entry.file_size == info['bytes'] and entry.CRC == info['crc32']
            if entry.file_size < 16 * 1024**2:
                assert hashlib.sha256(archive.read(member)).hexdigest() == info['sha256']
        with archive.open('training_upload/compact_patches_7_seed_42/images.pt') as compressed:
            with (DATA / 'images.pt').open('rb') as original:
                assert compressed.read(4096) == original.read(4096)
    os.replace(partial, archive_path)
    (FOLDER / 'bundle_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Verified archive: {archive_path} ({archive_path.stat().st_size / 1024**3:.2f} GiB)', flush=True)


if __name__ == '__main__':
    main()
