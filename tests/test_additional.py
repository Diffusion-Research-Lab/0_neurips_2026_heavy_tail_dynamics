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
from matplotlib.figure import Figure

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
    config["train"].update(device="cpu", n_updates=2, min_updates=2, validation_every=1,
                           batch_size=8, warmup_steps=0, log_every=1)
    config["evaluation"].update(n_samples=64, batch_size=32, loss_repeats=1)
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
        first = make_pools(config, 1, 0)
        second = make_pools(config, 1, 0)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        train, validation, reference, baseline = first
        self.assertEqual([len(x) for x in first], [30, 16, 64, 64])
        self.assertFalse(torch.equal(train[:16], validation))
        self.assertFalse(torch.equal(validation, reference[:16]))
        self.assertFalse(torch.equal(reference, baseline))
        self.assertFalse(torch.equal(train, make_pools(config, 1, 1)[0]))
        config["train_sizes"] = [5, 10, 30]
        torch.testing.assert_close(train[:10], make_pools(config, 1, 0)[0][:10], rtol=0, atol=0)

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
            data = torch.arange(size).float().reshape(-1, 1)
            with patch("toolkit.learning_curves._mean_loss", return_value=1.0):
                history, best_update, _ = fit_steps(model, data, data, settings, 7, small_config()["evaluation"])
            self.assertEqual(len(model.batches), 3)
            self.assertTrue(all(batch.shape == (8, 1) for batch in model.batches))
            self.assertTrue(all(0 <= batch.min() <= batch.max() < size for batch in model.batches))
            self.assertEqual(history[-1]["update"], 3)
            self.assertEqual(best_update, 1)
            self.assertAlmostEqual(history[-1]["lr"], settings["lr"] * settings["cosine_eta_min_ratio"])

    def test_validation_restores_best_weights_without_changing_training_random_stream(self):
        class ToyModel:
            _device = "cpu"
            _fdtype = torch.float32

            def __init__(self):
                self._net = torch.nn.Linear(1, 1)

            def loss(self, batch):
                return (self._net(batch) - torch.randn_like(batch)).square().mean()

        model = ToyModel()
        settings = {**small_config()["train"], "n_updates": 8, "min_updates": 4, "early_stopping_patience": 2}
        snapshots = []
        expected_rng = []

        def validation(*args):
            snapshots.append({key: value.clone() for key, value in model._net.state_dict().items()})
            expected_rng.append(torch.get_rng_state().clone())
            torch.manual_seed(123)
            return [2.0, 1.0, 1.5, 2.0][len(snapshots) - 1]

        with patch("toolkit.learning_curves._mean_loss", side_effect=validation):
            history, best_update, loss = fit_steps(model, torch.ones(8, 1), torch.ones(8, 1), settings, 7,
                                                   small_config()["evaluation"])
        self.assertEqual(history[-1]["update"], 4)
        self.assertEqual(best_update, 2)
        self.assertEqual(loss, 1.0)
        torch.testing.assert_close(torch.get_rng_state(), expected_rng[-1], rtol=0, atol=0)
        for key, value in model._net.state_dict().items():
            torch.testing.assert_close(value, snapshots[1][key], rtol=0, atol=0)

    def test_learning_curve_magnitude_tails_and_baseline_match_identical_samples(self):
        config = small_config()
        config.update(dimensions=[1], train_sizes=[10])
        reference = torch.linspace(-5, 5, 32).reshape(-1, 1).repeat(2, 1)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ASSET_DIR": directory}), patch(
                    "toolkit.learning_curves.make_pools", return_value=(reference[:10], reference[:16], reference, reference)), patch(
                    "toolkit.learning_curves.generate_samples", return_value=(-reference, None)):
                run(config)
                for path in benchmark_root(config).glob("d*/seed*/n*/*/metrics.pt"):
                    result = torch.load(path, weights_only=True)
                    for values in result["methods"].values():
                        torch.testing.assert_close(values["coordinate_tce"], torch.zeros(2, dtype=torch.float64), rtol=0, atol=0)
                    torch.testing.assert_close(result["quantiles"], torch.tensor([0.99, 0.9999], dtype=torch.float64))
        finally:
            torch.set_num_threads(previous_threads)

    def test_learning_curve_scores_exact_quantiles_with_equal_size_baseline_pools(self):
        config = small_config()
        config.update(dimensions=[1], train_sizes=[10])
        config["evaluation"]["n_samples"] = 10000
        reference = torch.arange(10000).float().reshape(-1, 1)
        from gendynamics.metrics import tail_coverage_curve
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ASSET_DIR": directory}), patch(
                    "toolkit.learning_curves.make_pools", return_value=(reference[:10], reference[:16], reference, reference)), patch(
                    "toolkit.learning_curves.generate_samples", return_value=(torch.zeros_like(reference), None)), patch(
                    "toolkit.learning_curves.tail_coverage_curve", wraps=tail_coverage_curve) as score:
                run(config)
                self.assertTrue(all(len(call.args[0]) == 10000 for call in score.call_args_list))
                result = point_directory(config, 1, 0, 10, "ddpm_v") / "result.json"
                row = json.loads(result.read_text())["row"]
                for key, probability in (("coordinate_tce_99", 0.01), ("coordinate_tce_99_99", 0.0001)):
                    self.assertAlmostEqual(row[key], math.log((probability + 1e-12) / 1e-12), places=10)
                    self.assertEqual(row[f"test_test_{key}"], 0.0)
        finally:
            torch.set_num_threads(previous_threads)

    def test_sweep_resume_checkpoint_recovery_and_complete_aggregation(self):
        config = small_config()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ASSET_DIR": directory}):
                root = benchmark_root(config)
                with self.assertRaises(FileNotFoundError):
                    figure(config, Path(directory))
                with self.assertLogs("toolkit.learning_curves", level="WARNING"):
                    self.assertIsNone(figure(config, Path(directory), skip_incomplete=True))
                run(config)
                results = list(root.glob("d*/seed*/n*/*/result.json"))
                self.assertEqual(len(results), 12)
                self.assertEqual(len(list(root.glob("d*/seed*/n*/*/checkpoint.pt"))), 8)
                for result in root.glob("d*/seed*/n*/ddim_v/result.json"):
                    self.assertEqual(json.loads(result.read_text())["checkpoint_method"], "ddpm_v")
                for result in results:
                    row = json.loads(result.read_text())["row"]
                    self.assertEqual(row["n_updates"], 2)
                    self.assertTrue(math.isfinite(row["coordinate_tce_99"]))
                    self.assertTrue(math.isfinite(row["coordinate_tce_99_99"]))
                    self.assertNotIn("coordinate_tce_area", row)
                    self.assertTrue(1 <= row["best_update"] <= row["n_updates"])
                    self.assertNotIn("mmd2", row)
                    self.assertNotIn("msle95", row)
                point = point_directory(config, 1, 0, 10, "ddpm_v") / "result.json"
                original = point.read_text()
                point.unlink()
                with patch("toolkit.learning_curves.fit_steps", side_effect=AssertionError("Retraining completed point")):
                    run(config)
                self.assertEqual(point.read_text(), original)
                original_save = Figure.savefig

                def save(plot, *args, **kwargs):
                    self.assertEqual([axis.get_title() for axis in plot.axes], ["d = 1", "d = 150"] * 2)
                    self.assertEqual([axis.get_ylabel() for axis in plot.axes],
                                     ["Coordinate TCE99%"] * 2 + ["Coordinate TCE99.99%"] * 2)
                    self.assertTrue(all(not axis.collections for axis in plot.axes))
                    self.assertEqual([[text.get_text() for text in legend.get_texts()] for legend in plot.legends],
                                     [["DDPM-V", "DDIM-V"], ["DLPM", "Test-test"]])
                    self.assertTrue(all([line.get_linestyle() for line in axis.lines] == [":", "--", "-", "--"]
                                        for axis in plot.axes))
                    return original_save(plot, *args, **kwargs)

                with patch.object(Figure, "savefig", autospec=True, side_effect=save):
                    self.assertTrue(figure(config, Path(directory)).is_file())
                with (root / "summary.csv").open() as handle:
                    summaries = list(csv.DictReader(handle))
                self.assertEqual(len(summaries), 24)
                self.assertEqual({float(row["quantile"]) for row in summaries}, {0.99, 0.9999})
                self.assertFalse(any("std" in key for key in summaries[0]))
                changed = copy.deepcopy(config)
                changed["train"]["lr"] *= 2
                with self.assertRaises(FileNotFoundError):
                    figure(changed, Path(directory))
                with patch("toolkit.learning_curves.fit_steps", side_effect=RuntimeError("Stale checkpoint retrains")):
                    with self.assertRaisesRegex(RuntimeError, "Stale checkpoint retrains"):
                        run(changed, dimensions=[1])
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
