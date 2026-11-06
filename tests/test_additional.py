"""Check additional experiments without requiring the optional author checkout."""

import copy
import csv
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from toolkit.learning_curves import figure, fit_steps, make_pools, point_directory, run
from toolkit.shariatan_et_al import msle
from toolkit.training import benchmark_root, load_config


ROOT = Path(__file__).resolve().parents[1]


def small_config():
    config = load_config(ROOT / "configs/additional/learning_curves.yaml")
    config["run"].update(name="learning_test", seeds=[0])
    config["train_sizes"] = [10, 30]
    config["dataset"]["validation_size"] = 16
    config["network"]["params"].update(width=16, depth=1, time_dim=8)
    for model in config["models"].values():
        model["params"]["n_steps"] = 4
    config["train"].update(device="cpu", n_updates=2, batch_size=8, warmup_steps=0, log_every=1)
    config["evaluation"].update(n_samples=64, batch_size=32, loss_repeats=1, tail_points=3,
                                mmd_subset=16, tail_probability_min=0.02)
    return config


class AdditionalTests(unittest.TestCase):
    def test_msle_identity_and_scale_change(self):
        real = torch.arange(1, 101, dtype=torch.float64).reshape(50, 2)
        self.assertEqual(msle(real, -real), 0.0)
        self.assertAlmostEqual(msle(real, real * 3), 0.05 * math.log(3) ** 2, places=12)
        with self.assertRaises(ValueError):
            msle(real, real * float("nan"))

    def test_pools_are_reproducible_independent_and_nested(self):
        config = small_config()
        first = make_pools(config, 5, 0)
        second = make_pools(config, 5, 0)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        train, validation, reference = first
        self.assertEqual([len(x) for x in first], [30, 16, 64])
        self.assertFalse(torch.equal(train[:16], validation))
        self.assertFalse(torch.equal(validation, reference[:16]))
        self.assertFalse(torch.equal(train, make_pools(config, 5, 1)[0]))
        config["train_sizes"] = [5, 10, 30]
        torch.testing.assert_close(train[:10], make_pools(config, 5, 0)[0][:10], rtol=0, atol=0)

    def test_update_and_batch_budgets_do_not_depend_on_dataset_size(self):
        class ToyModel:
            _device = "cpu"
            _fdtype = torch.float32

            def __init__(self):
                self._net = torch.nn.Linear(1, 1)
                self.batches = []

            def loss(self, batch):
                self.batches.append(batch.clone())
                return self._net(batch).square().mean()

        settings = {**small_config()["train"], "n_updates": 3, "batch_size": 8}
        for size in (2, 20):
            model = ToyModel()
            history = fit_steps(model, torch.arange(size).float().reshape(-1, 1), settings, 7)
            self.assertEqual(len(model.batches), 3)
            self.assertTrue(all(batch.shape == (8, 1) for batch in model.batches))
            self.assertTrue(all(0 <= batch.min() <= batch.max() < size for batch in model.batches))
            self.assertEqual(history[-1]["update"], 3)
            self.assertAlmostEqual(history[-1]["lr"], settings["lr"] * settings["cosine_eta_min_ratio"])

    def test_sweep_resume_checkpoint_recovery_and_complete_aggregation(self):
        config = small_config()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ASSET_DIR": directory}):
                root = benchmark_root(config)
                with self.assertRaises(FileNotFoundError):
                    figure(config, Path(directory))
                run(config)
                results = list(root.glob("d*/seed*/n*/*/result.json"))
                self.assertEqual(len(results), 18)
                self.assertEqual(len(list(root.glob("d*/seed*/n*/*/checkpoint.pt"))), 12)
                for result in root.glob("d*/seed*/n*/ddim_v/result.json"):
                    self.assertEqual(json.loads(result.read_text())["checkpoint_method"], "ddpm_v")
                for result in results:
                    row = json.loads(result.read_text())["row"]
                    self.assertEqual(row["n_updates"], 2)
                    self.assertTrue(math.isfinite(row["msle95"]))
                point = point_directory(config, 5, 0, 10, "ddpm_v") / "result.json"
                original = point.read_text()
                point.unlink()
                with patch("toolkit.learning_curves.fit_steps", side_effect=AssertionError("Retraining completed point")):
                    run(config)
                self.assertEqual(point.read_text(), original)
                self.assertTrue(figure(config, Path(directory)).is_file())
                with (root / "summary.csv").open() as handle:
                    summaries = list(csv.DictReader(handle))
                self.assertEqual(len(summaries), 18)
                self.assertTrue(all(row["msle95_std"] == "" for row in summaries))
                changed = copy.deepcopy(config)
                changed["train"]["lr"] *= 2
                with self.assertRaises(FileNotFoundError):
                    figure(changed, Path(directory))
                with patch("toolkit.learning_curves.fit_steps", side_effect=RuntimeError("Stale checkpoint retrains")):
                    with self.assertRaisesRegex(RuntimeError, "Stale checkpoint retrains"):
                        run(changed, dimensions=[5])
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
