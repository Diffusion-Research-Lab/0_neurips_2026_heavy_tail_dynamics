"""Check reproducibility and imports without benchtools installed."""

import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

import numpy as np
import torch

from toolkit.runtime import parse_dtype, set_seed


ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def test_dtype_aliases_and_invalid_types(self):
        self.assertEqual(parse_dtype("float32"), torch.float32)
        self.assertEqual(parse_dtype("DOUBLE"), torch.float64)
        with self.assertRaises(ValueError):
            parse_dtype("int32")

    def test_seed_reproduces_all_random_streams(self):
        set_seed(37)
        first = random.random(), np.random.rand(5), torch.randn(5)
        set_seed(37)
        second = random.random(), np.random.rand(5), torch.randn(5)
        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)
        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)

    def test_runners_import_when_benchtools_is_unavailable(self):
        code = """
import importlib.abc
import sys
class BlockBenchtools(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'benchtools' or fullname.startswith('benchtools.'):
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, BlockBenchtools())
import toolkit.evaluation
import toolkit.learning_curves
"""
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=os.environ.copy(),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
