"""Check ZIP extraction and restart reuse using tiny synthetic members."""
import tempfile
import unittest
from pathlib import Path
import zipfile

from .pathfm_finetune import extract_training_bundle, resolve_training_input


class BundleTests(unittest.TestCase):
    def test_upload_folder_layouts(self):
        for relative in ('upload', 'training_upload', 'upload/training_upload', 'Hist2ST/upload'):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                folder = root / relative / 'compact_patches_7_seed_42'
                folder.mkdir(parents=True)
                (folder / 'experiment.json').write_text('{}')
                found, _ = resolve_training_input(root / 'missing', root / 'missing.zip', [root])
                self.assertEqual(found, folder)

    def test_extract_resume_and_repair(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            required = ['images.pt', 'targets.pt', 'genes.json', 'patch_manifest.csv', 'experiment.json']
            archive = root / 'bundle.zip'
            with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
                for name in required:
                    output.writestr('training_upload/compact_patches_7_seed_42/' + name, name.encode())
            folder = extract_training_bundle(archive, root / 'local')
            before = (folder / 'images.pt').stat().st_mtime_ns
            extract_training_bundle(archive, root / 'local')
            self.assertEqual(before, (folder / 'images.pt').stat().st_mtime_ns)
            (folder / 'targets.pt').write_bytes(b'')
            extract_training_bundle(archive, root / 'local')
            for name in required:
                self.assertEqual((folder / name).read_bytes(), name.encode())

    def test_missing_members(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / 'empty.zip'
            with zipfile.ZipFile(archive, 'w'):
                pass
            with self.assertRaisesRegex(ValueError, 'missing required'):
                extract_training_bundle(archive, root / 'local')


if __name__ == '__main__':
    unittest.main()
