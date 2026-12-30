"""Portable model resources and explicit hub authentication, without GPU/network."""
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from twinrecon.checkpoint import load_identity
from twinrecon.resources import resolve_weights


class ResourceTests(unittest.TestCase):
    def test_checkout_metadata_directory_still_defaults_to_the_hub(self):
        from PIL import Image
        from twinrecon.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'weights').mkdir()
            (root / 'weights/manifest.json').write_text('{}')
            case = root / 'case/images'
            case.mkdir(parents=True)
            image = Image.new('RGBA', (8, 8), (100, 100, 100, 255))
            image.putpixel((0, 0), (0, 0, 0, 0))
            for number in range(2):
                image.save(case / f'{number:03d}.png')
            with patch('twinrecon.pipeline.TwinReconPipeline.from_pretrained') as load:
                main(['--input', str(case.parent), '--output', str(root / 'output')], root=root)
                self.assertEqual(load.call_args.args[0], 'Jian0000/TwinRecon')

    def test_local_directory_does_not_use_hub(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('huggingface_hub.snapshot_download') as download:
                self.assertEqual(resolve_weights(Path(directory)), Path(directory).resolve())
                download.assert_not_called()

    def test_missing_local_path_does_not_start_download(self):
        with patch('huggingface_hub.snapshot_download') as download:
            for missing in [Path('missing-resources'), './missing-resources', 'missing-resources']:
                with self.assertRaises(FileNotFoundError):
                    resolve_weights(missing)
            download.assert_not_called()

    def test_explicit_hub_repository_forwards_auth_without_persisting(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('huggingface_hub.snapshot_download', return_value=directory) as download:
                actual = resolve_weights('example-organization/example-model',
                    token='test-credential', revision='main', local_files_only=True)
                self.assertEqual(actual, Path(directory).resolve())
                self.assertEqual(download.call_args.kwargs['token'], 'test-credential')
                self.assertTrue(download.call_args.kwargs['local_files_only'])
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_compile_choice_is_explicit_at_load_time(self):
        from twinrecon.pipeline import TwinReconPipeline
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(TwinReconPipeline, '__init__', return_value=None) as init:
                TwinReconPipeline.from_pretrained(Path(directory), compile_image_encoder=True)
                self.assertTrue(init.call_args.kwargs['compile_image_encoder'])

    def test_portable_manifest_and_escape_rejection(self):
        required = ['twin/model.safetensors', 'vggt/model.safetensors',
                    'dinov3/model.safetensors', 'dinov3/config.json',
                    'shape_decoder/model.safetensors', 'shape_decoder/config.json']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in required:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'')
            manifest = {'format_version': 1, 'files': {
                name: {'size': 0, 'sha256': '0' * 64} for name in required}}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(load_identity(root), manifest)
            manifest['files']['../outside'] = {'size': 0, 'sha256': '0' * 64}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_identity(root)


class SplitRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.snapshot = self.root / 'snapshot'
        self.snapshot.mkdir()
        self.cache = self.root / 'cache'
        self.external = {}
        contents = {
            'twin/model.safetensors': b'joint weights',
            'shape_decoder/model.safetensors': b'decoder weights',
            'shape_decoder/config.json': b'{}',
            'vggt/model.safetensors': b'object weights',
            'dinov3/model.safetensors': b'official weights',
            'dinov3/config.json': b'{"model_type":"dinov3_vit"}',
        }
        self.manifest = {'format_version': 1, 'files': {
            name: {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
            for name, data in contents.items()}}
        self.dependencies = {'format_version': 1, 'dependencies': []}
        for component, prefix, repository in [
            ('VGGT-Object', 'vggt/', 'models/object-vggt'),
            ('DINOv3', 'dinov3/', 'models/official-dino'),
        ]:
            files = {}
            for name, data in contents.items():
                if not name.startswith(prefix):
                    continue
                remote = name.removeprefix(prefix)
                source = self.root / component / remote
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(data)
                self.external[(repository, remote)] = source
                files[remote] = {'local_path': name, **self.manifest['files'][name]}
            self.dependencies['dependencies'].append({
                'component': component, 'repo_id': repository,
                'revision': 'a' * 40, 'files': files})
        for name, data in contents.items():
            if name.startswith(('twin/', 'shape_decoder/')):
                path = self.snapshot / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        self.write_metadata()

    def write_metadata(self):
        (self.snapshot / 'manifest.json').write_text(json.dumps(self.manifest))
        (self.snapshot / 'dependencies.json').write_text(json.dumps(self.dependencies))

    def resolve(self, **options):
        return resolve_weights('models/joint', cache_dir=self.cache, **options)

    def downloader(self, *, repo_id, filename, **options):
        return str(self.external[(repo_id, filename)])

    def test_assembles_pinned_dependencies_and_keeps_credentials_out_of_files(self):
        with patch('huggingface_hub.snapshot_download', return_value=str(self.snapshot)), \
             patch('huggingface_hub.hf_hub_download', side_effect=self.downloader) as download:
            assembled = self.resolve(token='test-credential')
            self.assertEqual(load_identity(assembled), self.manifest)
            for call in download.call_args_list:
                self.assertEqual(call.kwargs['revision'], 'a' * 40)
                self.assertEqual(call.kwargs['token'], 'test-credential')
            self.assertEqual(download.call_count, 3)
            for path in assembled.rglob('*'):
                if path.is_file():
                    self.assertNotIn(b'test-credential', path.read_bytes())

    def test_reuses_verified_assembly_without_downloading_dependencies_again(self):
        with patch('huggingface_hub.snapshot_download', return_value=str(self.snapshot)), \
             patch('huggingface_hub.hf_hub_download', side_effect=self.downloader) as download:
            first = self.resolve()
            download.reset_mock()
            self.assertEqual(self.resolve(), first)
            download.assert_not_called()

    def test_offline_option_reaches_all_dependencies(self):
        with patch('huggingface_hub.snapshot_download', return_value=str(self.snapshot)) as snapshot, \
             patch('huggingface_hub.hf_hub_download', side_effect=self.downloader) as download:
            self.resolve(local_files_only=True)
            self.assertTrue(snapshot.call_args.kwargs['local_files_only'])
            self.assertTrue(all(call.kwargs['local_files_only'] for call in download.call_args_list))

    def test_accepts_official_dino_directory_without_dino_network_requests(self):
        with patch('huggingface_hub.snapshot_download', return_value=str(self.snapshot)), \
             patch('huggingface_hub.hf_hub_download', side_effect=self.downloader) as download:
            self.resolve(dinov3_directory=self.root / 'DINOv3')
            self.assertEqual(download.call_count, 1)
            self.assertEqual(download.call_args.kwargs['repo_id'], 'models/object-vggt')

    def test_rejects_corrupt_dependency_even_when_size_matches(self):
        source = self.external[('models/object-vggt', 'model.safetensors')]
        source.write_bytes(b'x' * source.stat().st_size)
        with patch('huggingface_hub.snapshot_download', return_value=str(self.snapshot)), \
             patch('huggingface_hub.hf_hub_download', side_effect=self.downloader):
            with self.assertRaisesRegex(ValueError, 'vggt/model.safetensors'):
                self.resolve()
        self.assertFalse(any(self.cache.rglob('manifest.json')))

    def test_rejects_dependency_path_escape_before_download(self):
        self.dependencies['dependencies'][0]['files']['model.safetensors']['local_path'] = '../escaped'
        self.write_metadata()
        with patch('huggingface_hub.snapshot_download', return_value=str(self.snapshot)), \
             patch('huggingface_hub.hf_hub_download') as download:
            with self.assertRaises(ValueError):
                self.resolve()
            download.assert_not_called()

    def test_rejects_unpinned_dependency(self):
        self.dependencies['dependencies'][0]['revision'] = 'main'
        self.write_metadata()
        with patch('huggingface_hub.snapshot_download', return_value=str(self.snapshot)):
            with self.assertRaisesRegex(ValueError, 'fixed commit'):
                self.resolve()

    def test_rejects_conflicting_dependency_checksum(self):
        self.dependencies['dependencies'][0]['files']['model.safetensors']['sha256'] = '0' * 64
        self.write_metadata()
        with patch('huggingface_hub.snapshot_download', return_value=str(self.snapshot)):
            with self.assertRaisesRegex(ValueError, 'checksum disagrees'):
                self.resolve()
