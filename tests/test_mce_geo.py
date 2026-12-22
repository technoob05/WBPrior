import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fake_pil = types.ModuleType('PIL')
fake_pil.Image = types.SimpleNamespace(Image=object)
with patch.dict(sys.modules, {'numpy': types.ModuleType('numpy'), 'PIL': fake_pil,
                             'cv2': types.ModuleType('cv2')}):
    corruption = load_module('corruption_geo_test', CODE / 'wbprior/data/corruption_geo.py')
CONDITIONS = corruption.CORRUPTION_CONDITIONS[1:]


class MetricTests(unittest.TestCase):
    def test_floor_and_direction(self):
        observed = {c: 90 for c in CONDITIONS}
        ref = {c: 99 for c in CONDITIONS}
        self.assertAlmostEqual(corruption.mce_geo(observed, ref), 2.0)
        ref2 = {c: 80 for c in CONDITIONS}
        self.assertAlmostEqual(corruption.mce_geo(observed, ref2), 0.5)

    def test_rejects_missing_nonfinite_and_invalid_values(self):
        ref = {c: 50 for c in CONDITIONS}
        with self.assertRaises(ValueError):
            corruption.mce_geo({}, ref)
        for value in (None, True, '50', math.nan, math.inf, -1, 101):
            bad = dict(ref)
            bad[CONDITIONS[0]] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                corruption.mce_geo(ref, bad)
        with self.assertRaises(ValueError):
            corruption.mce_geo(ref, 90.0)

    def test_reference_validation(self):
        original = {'experiment': 'IBN_SUES200', 'final_results': {
            c: {d: {'R@1': 50.0} for d in ('D2S', 'S2D')} for c in CONDITIONS}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ref.json'
            path.write_text(json.dumps(original))
            self.assertEqual(corruption.load_mce_reference(path)['D2S'][CONDITIONS[0]], 50.0)
            for edit in ('wrong_experiment', 'missing_direction', 'missing_condition', 'invalid_value'):
                value = json.loads(json.dumps(original))
                if edit == 'wrong_experiment':
                    value['experiment'] = 'WBPrior_DenseUAV'
                elif edit == 'missing_direction':
                    del value['final_results'][CONDITIONS[0]]['S2D']
                elif edit == 'missing_condition':
                    del value['final_results'][CONDITIONS[0]]
                else:
                    value['final_results'][CONDITIONS[0]]['D2S']['R@1'] = 101
                path.write_text(json.dumps(value))
                with self.subTest(edit=edit), self.assertRaises(ValueError):
                    corruption.load_mce_reference(path)

    def test_evaluator_uses_direction_and_accepts_one_direction(self):
        fake_torch = types.ModuleType('torch')
        fake_torch.no_grad = lambda: lambda fn: fn
        pkg = types.ModuleType('metric_test')
        pkg.__path__ = []
        data = types.ModuleType('metric_test.data')
        data.__path__ = []
        engine = types.ModuleType('metric_test.engine')
        engine.__path__ = []
        config = types.ModuleType('metric_test.config')
        config.CFG = types.SimpleNamespace(CORRUPTION_SEVERITY=5)
        modules = {'torch': fake_torch, 'metric_test': pkg, 'metric_test.data': data,
                   'metric_test.engine': engine, 'metric_test.config': config,
                   'metric_test.data.corruption_geo': corruption}
        reference = {'D2S': {c: 80 for c in CONDITIONS},
                     'S2D': {c: 90 for c in CONDITIONS}}
        class Model:
            def eval(self):
                pass
        with patch.dict(sys.modules, modules):
            evaluator = load_module('metric_test.engine.evaluator_corruption_geo',
                                    CODE / 'wbprior/engine/evaluator_corruption_geo.py')
            def both(model, ds, device, cfg, weather_drone_aug):
                return {'D2S': {'R@1': 90, 'AP': 90}, 'S2D': {'R@1': 90, 'AP': 90}}
            result = evaluator.evaluate_corruption(Model(), None, None, both, reference=reference)
            self.assertAlmostEqual(result['D2S']['mCE_geo'], 0.5)
            self.assertAlmostEqual(result['S2D']['mCE_geo'], 1.0)
            def one(model, ds, device, cfg, weather_drone_aug):
                return {'D2S': {'R@1': 90, 'AP': 90}}
            self.assertNotIn('S2D', evaluator.evaluate_corruption(Model(), None, None, one, reference=reference))
            with self.assertRaises(ValueError):
                evaluator.evaluate_corruption(Model(), None, None, one,
                    cfg=types.SimpleNamespace(CORRUPTION_SEVERITY=1), reference=reference)
            without = evaluator.evaluate_corruption(Model(), None, None, one)
            self.assertIsNone(without['D2S']['mCE_geo'])
            self.assertAlmostEqual(without['D2S']['mean_corrupt_R@1'], 90)


if __name__ == '__main__':
    unittest.main()
