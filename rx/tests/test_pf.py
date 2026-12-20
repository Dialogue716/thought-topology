"""Host preflight using fixtures only. Neither CUDA nor real host probes are invoked."""
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import build_rx
A100 = 'NVIDIA A100-SXM4-40GB, 8.0, 40536, 40000, Disabled'
L4 = 'NVIDIA L4, 8.9, 23034, 22450, [N/A]'


class PreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with zipfile.ZipFile(build_rx.io.BytesIO(build_rx.base_payload())) as z:
            z.extractall(self.root)
        for name in ('rx_core.py', 'rx_forced.py', 'rx_pf.py'):
            shutil.copyfile(ROOT / 'src' / name, self.root / name)
        for patch in (mock.patch.object(sys, 'path', [str(self.root)] + sys.path),
                      mock.patch.dict(sys.modules), mock.patch.dict(os.environ, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)
        for k in list(sys.modules):
            if k in ('rx_core', 'rx_forced', 'rx_pf', 'scripts') or k.startswith('scripts.'):
                sys.modules.pop(k)
        with mock.patch.object(subprocess, 'check_output', side_effect=AssertionError('import ran a probe')):
            self.mod = importlib.import_module('rx_pf')
        self.freeze = self.root / 'provenance' / 'pip-freeze.txt'
        self.freeze.parent.mkdir()
        self.pins = (self.root / 'pins.txt').read_text()
        self.freeze.write_text(self.pins)

    def probe(self, text):
        with mock.patch.object(subprocess, 'check_output', return_value=text) as f:
            result = self.mod.probe_gpu()
            self.assertEqual(f.call_args.args[0][0], 'nvidia-smi')
            self.assertEqual(f.call_args.kwargs['timeout'], 12)
            return result

    def test_packaged_preflight_inputs(self):
        pkg = self.mod.pf
        self.assertEqual(pkg.direct_pins()['numpy'], '2.2.6')
        self.assertEqual(pkg.direct_pins()['torch'], '2.8.0')
        (self.root / 'config.json').write_text(json.dumps(dict(model_type='qwen3', max_position_embeddings=20480)))
        profile = pkg.model_context(self.root)
        self.assertEqual(profile['max_num_seqs'], 4)
        self.assertEqual(profile['prompt_limit'], 16384)
        from lab.backend import template_behavior
        self.assertTrue(callable(template_behavior))

    def test_full_supported_cards(self):
        self.assertEqual(self.probe(A100), ('NVIDIA A100-SXM4-40GB', 'A100'))
        self.assertEqual(self.probe(A100.replace('40GB', '80GB').replace('40536, 40000', '81251, 79990'))[1], 'A100')
        self.assertEqual(self.probe(L4), ('NVIDIA L4', 'L4'))
        self.assertEqual(self.probe('NVIDIA L4, 8.9, 22000, 19800, N/A')[1], 'L4')

    def test_refuse_partition_unknown_card_or_insufficient_memory(self):
        for bad in ('', L4 + '\n' + A100, A100.replace('Disabled', 'Enabled'), A100.replace('Disabled', 'N/A'),
                    A100.replace('40GB', '40GB MIG 1g.5gb'), A100.replace('40536, 40000', '10240, 10000'),
                    L4.replace('8.9', '8.0'), A100.replace('8.0', '8.9'), L4.replace('L4', 'T4'),
                    L4.replace('22450', '20200'), L4.replace('22450', 'unknown'), L4.replace('22450', '34000')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.probe(bad)
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES='MIG-FAKE'), self.assertRaises(ValueError):
            self.probe(A100)
        with mock.patch.object(subprocess, 'check_output', side_effect=subprocess.TimeoutExpired('mock', 12)):
            with self.assertRaises(ValueError):
                self.mod.probe_gpu()

    def test_python_priority_and_fallback_on_venv_failure(self):
        versions = {'/new': '3.12.30', '/exact': '3.12.3', '/other': '3.11.0', '/pre': '3.12.4rc1'}
        def call(path, flag, command):
            if command == 'ID':
                return json.dumps([[3, int(versions[path].split('.')[1])], 'cpython', False])
            return versions[path]
        host = SimpleNamespace(IDENTITY='ID', candidates=lambda: list(versions), call=call, probe=mock.Mock())
        self.assertEqual(self.mod.pick_python(host), ('/exact', '3.12.3'))
        host.probe.assert_called_once_with('/exact', Path('/content'))
        host.probe.side_effect = [ValueError('venv'), 'ensurepip']
        self.assertEqual(self.mod.pick_python(host), ('/new', '3.12.30'))
        host.probe.side_effect = OSError
        with self.assertRaises(ValueError):
            self.mod.pick_python(host)

    def test_full_registry_freeze(self):
        self.freeze.write_text('\n'.join(reversed(self.pins.replace('typing_extensions', 'typing-extensions').splitlines())))
        self.assertEqual(self.mod.check_freeze(self.root)['vllm'], '0.10.2')
        for changed in (self.pins.replace('pip==25.2', 'pip==21.1'), self.pins + '\nmore==1',
                        self.pins + '\nvllm==0.10.2', self.pins + '\na @ /mock', '\n'.join(self.pins.splitlines()[1:])):
            self.freeze.write_text(changed)
            with self.assertRaises(ValueError):
                self.mod.check_freeze(self.root)

    def test_wrap_ac31_device_check_and_refuse_torch_disagreement(self):
        mockhw = dict(device='NVIDIA L4', capability=[8, 9], gpu_memory_free=22000 * 1024**2,
                      gpu_memory_total=23034 * 1024**2)
        with mock.patch.object(sys, 'version_info', (3, 12, 3)), mock.patch.dict(os.environ, TT_WORKSPACE=str(self.root)), \
                mock.patch.object(subprocess, 'check_output', return_value=L4), \
                mock.patch.object(self.mod, '_ac31_hardware', return_value=mockhw) as hw:
            self.assertEqual(self.mod.pf.hardware('bfloat16'), mockhw)
            hw.assert_called_once_with('bfloat16')
            with self.assertRaises(ValueError):
                self.mod.pf.hardware('float16')
            mockhw['gpu_memory_free'] //= 2
            with self.assertRaises(ValueError):
                self.mod.pf.hardware('bfloat16')
            mockhw.update(device='NVIDIA A100-SXM4-40GB', capability=[8, 0], gpu_memory_total=40000 * 1024**2,
                          gpu_memory_free=39000 * 1024**2)
            with self.assertRaises(ValueError):
                self.mod.pf.hardware('bfloat16')


if __name__ == '__main__':
    unittest.main()
