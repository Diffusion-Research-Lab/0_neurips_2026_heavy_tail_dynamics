"""Render completed evaluation artifacts without waiting for the remaining jobs."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from matplotlib.figure import Figure

from toolkit.evaluation import figures
from toolkit.plotting import STYLES, model_legends, tce_ylim


ROOT = Path(__file__).resolve().parents[1]


class FigureTests(unittest.TestCase):
    def test_legends_have_the_requested_model_columns(self):
        plot = Figure()
        axis = plot.subplots()
        handles = {name: axis.plot([0, 1], [0, 1], label=style[0])[0] for name, style in STYLES.items()}
        model_legends(plot, handles)
        self.assertEqual([[text.get_text() for text in legend.get_texts()] for legend in plot.legends],
                         [["DLPM (zero)", "t-EDM (zero)", "Linear Gaussian flow", "DDPM-V", "DDIM-V"],
                          ["DLPM", "t-EDM", "Test-test"]])

    def test_tail_spikes_are_clipped_without_mutating_metric_values(self):
        plot = Figure()
        axis = plot.subplots()
        curves = {"first": torch.ones(21), "second": torch.full((21,), 2.0),
                  "third": torch.full((21,), 3.0), "spike": torch.ones(21), "test_test": torch.zeros(21)}
        curves["spike"][-1] = 100
        tce_ylim(axis, curves)
        self.assertEqual(axis.get_ylim()[0], 0)
        self.assertLess(axis.get_ylim()[1], 10)
        self.assertEqual(curves["spike"][-1], 100)
        self.assertTrue(any("clipped" in text.get_text() for text in axis.texts))
        curves["control_zero"] = torch.full((21,), 10.0)
        tce_ylim(axis, curves)
        self.assertGreaterEqual(axis.get_ylim()[1], 10)

    def test_completed_evaluations_render_while_pending_ones_are_skipped(self):
        configs = [ROOT / "configs/1_synthetic_heavy_tail.yaml", ROOT / "configs/2_synthetic_alpha_stable_mixture.yaml",
                   ROOT / "configs/6_cifar100_lt.yaml"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = root / "assets/synthetic_heavy_tail/evaluation/metrics.pt"
            metrics.parent.mkdir(parents=True)
            torch.save({"probabilities": torch.tensor([0.1, 0.01, 0.001]),
                        "methods": {name: {"coordinate_tce": torch.ones(3), "maximum_event_tce": torch.ones(3),
                                           "mmd2": 0.5} for name in STYLES}}, metrics)
            cifar_metrics = root / "assets/cifar100_lt/evaluation/metrics.pt"
            cifar_metrics.parent.mkdir(parents=True)
            torch.save({"label_metrics": {"rare_recovery_valid": True, "methods": {
                name: {"rare_recovery_pct": 25.0, "label_tv_pct": 50.0} for name in STYLES if name != "test_test"}}},
                cifar_metrics)
            with patch.dict(os.environ, {"ASSET_DIR": str(root / "assets")}), patch(
                    "toolkit.evaluation.__file__", str(root / "toolkit/evaluation.py")), patch(
                    "toolkit.plotting.__file__", str(root / "toolkit/plotting.py")), patch(
                    "toolkit.evaluation._draw_model") as draw:
                with self.assertLogs(level="WARNING") as messages:
                    paths = figures(configs, ROOT / "configs/additional/learning_curves.yaml")
            draw.assert_not_called()
            self.assertEqual(len(paths), 4)
            self.assertTrue(all(path.parent == root / "figures" and path.stat().st_size > 0 for path in paths[:3]))
            self.assertEqual(paths[3], root / "tables/cifar100_lt__label_recovery__table.tex")
            self.assertIn(f"% Evaluation artifact: {cifar_metrics}", paths[3].read_text())
            self.assertFalse((root / "_figures").exists())
            self.assertFalse((root / "_tables").exists())
            self.assertTrue(any("skip unfinished evaluation" in message for message in messages.output))
            self.assertTrue(any("skip unfinished learning curves" in message for message in messages.output))

    def test_no_completed_evaluations_warn_without_failing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"ASSET_DIR": directory}), patch(
                    "toolkit.evaluation.__file__", str(root / "toolkit/evaluation.py")):
                with self.assertLogs("toolkit.evaluation", level="WARNING"):
                    self.assertEqual(figures([ROOT / "configs/1_synthetic_heavy_tail.yaml"]), [])

    def test_learning_curves_render_even_when_main_evaluations_are_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def draw_curves(config, output_dir, *, skip_incomplete):
                self.assertTrue(skip_incomplete)
                path = output_dir / "learning_curves.pdf"
                path.write_bytes(b"saved curve")
                return path

            with patch.dict(os.environ, {"ASSET_DIR": directory}), patch(
                    "toolkit.evaluation.__file__", str(root / "toolkit/evaluation.py")), patch(
                    "toolkit.learning_curves.figure", side_effect=draw_curves):
                with self.assertLogs("toolkit.evaluation", level="WARNING"):
                    paths = figures([ROOT / "configs/1_synthetic_heavy_tail.yaml"],
                                    ROOT / "configs/additional/learning_curves.yaml")
            self.assertEqual(paths, [root / "figures/learning_curves.pdf"])
            self.assertEqual(paths[0].read_bytes(), b"saved curve")


if __name__ == "__main__":
    unittest.main()
