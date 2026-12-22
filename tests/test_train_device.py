import ast
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


SOURCE = Path(__file__).resolve().parents[1] / 'scripts/train.py'
module = ast.parse(SOURCE.read_text())
function = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == '_configure_device')
namespace = {'torch': torch}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), 'exec'), namespace)
configure_device = namespace['_configure_device']


class TrainDeviceTests(unittest.TestCase):
    def test_auto_preserves_cuda_cpu_preference(self):
        for available, expected in ((True, 'cuda'), (False, 'cpu')):
            cfg = types.SimpleNamespace(USE_AMP=True)
            with patch.object(torch.cuda, 'is_available', return_value=available):
                self.assertEqual(configure_device(cfg, 'auto').type, expected)
            self.assertTrue(cfg.USE_AMP)

    def test_mps_disables_cuda_amp(self):
        cfg = types.SimpleNamespace(USE_AMP=True)
        with patch.object(torch.backends.mps, 'is_available', return_value=True):
            self.assertEqual(configure_device(cfg, 'mps').type, 'mps')
        self.assertFalse(cfg.USE_AMP)

    def test_explicit_unsupported_device_fails(self):
        cfg = types.SimpleNamespace(USE_AMP=True)
        with patch.object(torch.backends.mps, 'is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'MPS'):
                configure_device(cfg, 'mps')
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA'):
                configure_device(cfg, 'cuda')
        with self.assertRaises(ValueError):
            configure_device(cfg, 'bogus')
        self.assertTrue(cfg.USE_AMP)

    def test_explicit_cpu(self):
        cfg = types.SimpleNamespace(USE_AMP=False)
        self.assertEqual(configure_device(cfg, 'cpu').type, 'cpu')
        self.assertFalse(cfg.USE_AMP)


if __name__ == '__main__':
    unittest.main()
