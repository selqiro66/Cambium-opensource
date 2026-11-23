import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / 'model_tests/qwen3b/model_assets.py'
spec = importlib.util.spec_from_file_location('checkpoint_assets', MODULE)
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


class Response(io.BytesIO):
    headers = {'Content-Type': 'application/octet-stream'}


class ModelAssetsTest(unittest.TestCase):
    def index(self, bundle, content):
        index = {'repository': 'selqiro66/Cambium-opensource', 'tag': 'checkpoints-v1', 'assets': {
            'model/weights.bin': {'name': 'test-weights', 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}}}
        (bundle / 'release_assets.json').write_text(json.dumps(index), encoding='utf-8')

    def test_existing_files_do_not_request_credentials_or_network(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            self.index(bundle, b'weights')
            (bundle / 'model').mkdir()
            (bundle / 'model/weights.bin').write_bytes(b'weights')
            with patch.object(assets, 'github_token') as credentials, patch.object(assets, 'open_request') as network:
                assets.ensure_model_assets(bundle)
                credentials.assert_not_called()
                network.assert_not_called()

    def test_download_is_verified_before_installation(self):
        for downloaded, valid in [(b'weights', True), (b'corrupt', False)]:
            with self.subTest(valid=valid), tempfile.TemporaryDirectory() as directory:
                bundle = Path(directory)
                self.index(bundle, b'weights')
                release = {'assets': [{'name': 'test-weights', 'size': 7,
                    'url': 'https://api.github.com/repos/selqiro66/Cambium-opensource/releases/assets/1'}]}
                with patch.object(assets, 'github_token', return_value=None), patch.object(assets, 'open_request',
                        side_effect=[Response(json.dumps(release).encode()), Response(downloaded)]):
                    if valid:
                        assets.ensure_model_assets(bundle)
                        self.assertEqual((bundle / 'model/weights.bin').read_bytes(), b'weights')
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'checksum'):
                            assets.ensure_model_assets(bundle)
                        self.assertFalse((bundle / 'model/weights.bin').exists())

    def test_cross_host_redirect_removes_authentication(self):
        request = urllib.request.Request('https://api.github.com/repos/example/releases/assets/1',
                                         headers={'Authorization': 'Bearer test-only'})
        redirected = assets.SafeRedirects().redirect_request(request, None, 302, 'Found', {},
                                                              'https://objects.githubusercontent.com/signed-asset')
        self.assertIsNone(redirected.get_header('Authorization'))
