"""Check benchmark configuration and core evaluation paths."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from toolkit.evaluation import _image_labels, _image_summary, _draw_model, _nearest_class_similarity, _reference, _score
from toolkit.plotting import _image_table
from toolkit.networks import MLP_PARAMS
from toolkit.training import _build_network, load_config, restore_model


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    def test_all_datasets_enable_the_same_four_models(self):
        configs = sorted((ROOT / "configs").glob("*.yaml"))
        self.assertEqual(len(configs), 6)
        expected = {"ddpm_v", "dlpm_eps", "tedm_origin", "gaussian_flow_linear"}
        for path in configs:
            with self.subTest(config=path.name):
                config = load_config(path)
                self.assertEqual(set(config["models"]), expected)
                self.assertIn(config["dataset"]["kind"], {"synthetic", "tabular", "image"})
                if config["dataset"]["name"].startswith("hrrr_"):
                    self.assertIn(config["run"]["name"], {"hrrr_east_hourly", "hrrr_west_hourly"})
                    self.assertTrue(config["dataset"]["file"].endswith("_nonzero.pt"))
        cifar = load_config(ROOT / "configs" / "6_cifar100_lt.yaml")
        self.assertEqual(cifar["network"]["name"], "transformer")
        self.assertEqual(cifar["network"]["params"]["num_layers"], 2)

    def test_all_vector_benchmarks_share_the_same_mlp(self):
        for path in sorted((ROOT / "configs").rglob("*.yaml")):
            config = load_config(path)
            if config["network"]["name"] == "mlp":
                self.assertEqual(config["network"]["params"], MLP_PARAMS, path.name)
        config = load_config(ROOT / "configs/1_synthetic_heavy_tail.yaml")
        for dim in (1, 2, 5, 30, 50, 150):
            net = _build_network(config, (dim,))
            self.assertEqual(net.inp.out_features, 240)
            self.assertEqual(len(net.blocks), 4)
            self.assertEqual(net.time_dim, 128)

    def test_ddim_reuses_ddpm_weights_and_is_deterministic_given_source(self):
        config = load_config(ROOT / "configs/1_synthetic_heavy_tail.yaml")
        config["network"]["params"].update(width=16, depth=1, time_dim=8)
        config["run"]["dtype"] = "float32"
        net = _build_network(config, (5,))
        checkpoint = {"config": config, "model_name": "ddpm_v", "sample_shape": (5,), "normalization": None,
                      "model_params": {"n_steps": 4, "sigma_max": 2.0, "sampler": "ddpm"},
                      "model_state": net.state_dict()}
        ddpm = restore_model(checkpoint)
        ddim = restore_model(checkpoint, sampler="ddim")
        self.assertEqual(ddim._sampler, "ddim")
        self.assertEqual(ddim._eta, 0.0)
        self.assertEqual(ddim._n_steps, ddpm._n_steps)
        self.assertEqual(checkpoint["model_params"]["sampler"], "ddpm")
        for a, b in zip(ddpm._net.parameters(), ddim._net.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        source = torch.randn(6, 5)
        torch.manual_seed(12)
        first = ddim.sample(sample_source=source.clone())
        torch.manual_seed(47)
        second = ddim.sample(sample_source=source.clone())
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertFalse(torch.equal(first, ddpm.sample(sample_source=source.clone())))

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ASSET_DIR": directory}):
            root = Path(directory)
            checkpoint_path = root / config["run"]["name"] / "models/ddpm_v/checkpoint.pt"
            checkpoint_path.parent.mkdir(parents=True)
            torch.save(checkpoint, checkpoint_path)
            endpoint_path = root / "ddim.pt"
            expected = _draw_model(config, "ddim_v", 6, 17, 3, "cpu", endpoint_path)
            with patch("toolkit.evaluation.restore_model", side_effect=AssertionError("Expected cached endpoints")):
                actual = _draw_model(config, "ddim_v", 6, 17, 3, "cpu", endpoint_path)
            torch.testing.assert_close(actual, expected)
            checkpoint["model_state"]["out.bias"].add_(1)
            torch.save(checkpoint, checkpoint_path)
            changed = _draw_model(config, "ddim_v", 6, 17, 3, "cpu", endpoint_path)
            self.assertFalse(torch.equal(changed, expected))
            config["network"]["params"]["width"] = 32
            with self.assertRaisesRegex(ValueError, "outdated network"):
                _draw_model(config, "ddim_v", 6, 17, 3, "cpu", endpoint_path)

    def test_synthetic_reference_and_tail_metric_pipeline(self):
        config = load_config(ROOT / "configs" / "1_synthetic_heavy_tail.yaml")
        reference = _reference(config, 80, 3)
        self.assertEqual(reference.shape, (80, 150))
        reference = torch.cat((reference, reference))
        result = _score(
            {**config, "evaluation": {"tail_probability_max": 0.1, "tail_probability_min": 0.01,
                                      "tail_points": 3, "feature_block": 4, "mmd_subset": 16}},
            reference,
            {"ddpm_v": reference.clone(), "dlpm_eps": -reference},
            "cpu",
        )
        self.assertEqual(result["methods"]["ddpm_v"]["coordinate_tce"].shape, (3,))
        self.assertEqual(result["methods"]["test_test"]["maximum_event_tce"].shape, (3,))
        for method in ("ddpm_v", "dlpm_eps", "test_test"):
            torch.testing.assert_close(result["methods"][method]["coordinate_tce"], torch.zeros(3, dtype=torch.float64),
                                       rtol=0, atol=0)

    def test_cifar_label_readout_uses_equal_reference_and_generated_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "assets" / "datasets" / "cifar.pt"
            data_path.parent.mkdir(parents=True)
            generator = torch.Generator().manual_seed(1)
            payload = {
                "train": torch.rand(100, 3, 32, 32, generator=generator),
                "train_labels": torch.arange(100),
                "val": torch.rand(6, 3, 32, 32, generator=generator),
                "val_labels": torch.arange(6) % 3,
                "test": torch.rand(6, 3, 32, 32, generator=generator),
                "test_labels": torch.arange(6) % 3,
                "classifier_train": torch.randint(0, 256, (100, 3, 32, 32), generator=generator, dtype=torch.uint8),
                "classifier_train_labels": torch.arange(100),
                "classifier_calibration": torch.randint(0, 256, (12, 3, 32, 32), generator=generator,
                                                        dtype=torch.uint8),
                "classifier_calibration_labels": torch.zeros(12, dtype=torch.long),
            }
            torch.save(payload, data_path)
            config = {
                "run": {"name": "cifar_test", "seed": 0},
                "dataset": {"file": data_path.name},
                "evaluation": {"classifier_epochs": 1, "classifier_batch_size": 6},
            }
            samples = {"ddpm_v": torch.rand(5, 3, 32, 32, generator=generator) * 2 - 1}

            class ToyProbe(torch.nn.Module):
                def __init__(self, _):
                    super().__init__()
                    self.bias = torch.nn.Parameter(torch.tensor(0.0))

                def forward(self, images, return_features=False):
                    logits = torch.zeros(len(images), 100, device=images.device)
                    logits[:, 0] = 1 + self.bias
                    features = images.mean(dim=(2, 3))
                    return (logits, features) if return_features else logits

            probe_path = root / "assets" / "cifar_test" / "evaluation" / "label_probe_balanced_resnet18.pt"
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                with patch.dict(os.environ, {"ASSET_DIR": str(root / "assets")}), patch(
                        "toolkit.evaluation._CifarLabelProbe", ToyProbe):
                    counts = _image_labels(config, samples.items(), "cpu", reference_count=5)
            finally:
                torch.set_num_threads(previous_threads)
            self.assertTrue(probe_path.is_file())
            self.assertEqual(int(counts["reference"].sum()), 5)
            self.assertEqual(int(counts["reference_true"].sum()), 5)
            self.assertEqual(int(counts["ddpm_v"].sum()), 5)
            self.assertLessEqual(int(counts["accepted_rare"]["ddpm_v"].sum()), 5)
            self.assertEqual(len(counts["rare_classes"]), 20)

    def test_same_class_support_rejects_distant_features(self):
        bank = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1])
        features = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        similarity = _nearest_class_similarity(features, labels, bank, labels)
        self.assertEqual(similarity.tolist(), [1.0, 0.0])

    def test_cifar_rare_class_recovery_metrics(self):
        counts = {
            "reference": torch.tensor([4, 2]),
            "reference_true": torch.tensor([4, 2]),
            "rare_classes": torch.tensor([1]),
            "probe_correct": 6,
            "probe_rare_correct": 2,
            "probe_rare_total": 2,
            "calibration_precision": 1.0,
            "ddpm_v": torch.tensor([5, 1]),
            "ddim_v": torch.tensor([5, 1]),
            "dlpm_eps": torch.tensor([4, 2]),
            "dlpm_eps_zero": torch.tensor([5, 1]),
            "tedm_origin": torch.tensor([3, 3]),
            "tedm_origin_zero": torch.tensor([4, 2]),
            "gaussian_flow_linear": torch.tensor([6, 0]),
        }
        counts["accepted_rare"] = {name: value.clone() for name, value in counts.items() if isinstance(value, torch.Tensor)}
        result = _image_summary(counts)
        self.assertFalse(result["rare_recovery_valid"])
        self.assertAlmostEqual(result["reference_rare_mass_pct"], 100 / 3, places=5)
        self.assertAlmostEqual(result["methods"]["ddpm_v"]["rare_recovery_pct"], 50)
        self.assertAlmostEqual(result["methods"]["dlpm_eps"]["label_tv_pct"], 0)
        self.assertAlmostEqual(result["methods"]["dlpm_eps_zero"]["rare_recovery_pct"], 50)
        self.assertAlmostEqual(result["methods"]["tedm_origin"]["rare_recovery_pct"], 150, places=4)
        self.assertAlmostEqual(result["methods"]["gaussian_flow_linear"]["rare_recovery_pct"], 0)
        counts["accepted_rare"]["ddpm_v"] = torch.tensor([5, 0])
        self.assertEqual(_image_summary(counts)["methods"]["ddpm_v"]["rare_recovery_pct"], 0)

        with tempfile.TemporaryDirectory() as directory:
            paths = _image_table({"run": {"name": "cifar_test"}},
                                 {"label_metrics": result, "source_metrics": {"path": "/run/metrics.pt", "sha256": "abc123"}},
                                 Path(directory))
            self.assertEqual([path.suffix for path in paths], [".tex"])
            table = paths[0].read_text(encoding="utf-8")
            self.assertIn("% Evaluation artifact: /run/metrics.pt", table)
            self.assertIn("% SHA256: abc123", table)
            self.assertNotIn("DLPM (zero)", table)
            self.assertNotIn("t-EDM (zero)", table)
            self.assertIn("DDIM-V", table)
            self.assertIn("\\CIFARTableWidth", table)
            self.assertNotIn("Rare $\\uparrow$", table)
            self.assertIn("Reference target & 0.0", table)

            counts["accepted_rare"]["ddpm_v"] = torch.tensor([5, 1])
            counts = {key: value * 20 if isinstance(value, torch.Tensor) and key != "rare_classes" else value
                      for key, value in counts.items()}
            counts["accepted_rare"] = {key: value * 20 for key, value in counts["accepted_rare"].items()}
            counts["probe_correct"] = 120
            counts["probe_rare_correct"] = counts["probe_rare_total"] = 40
            validated = _image_summary(counts)
            self.assertTrue(validated["rare_recovery_valid"])
            _image_table({"run": {"name": "cifar_test"}}, {"label_metrics": validated}, Path(directory))
            self.assertIn("Rare $\\uparrow$", paths[0].read_text(encoding="utf-8"))

    def test_zero_controls_reuse_trained_sampler_without_training(self):
        class ToyModel:
            def __init__(self):
                self._net = torch.nn.Linear(2, 2)
                torch.nn.init.ones_(self._net.weight)
                torch.nn.init.ones_(self._net.bias)

            def sample(self, count):
                return self._net(torch.randn(count, 2))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"run": {"name": "toy"}}
            for source in ("dlpm_eps", "tedm_origin"):
                checkpoint = root / "toy" / "models" / source / "checkpoint.pt"
                checkpoint.parent.mkdir(parents=True)
                torch.save({"sample_shape": (2,), "normalization": None}, checkpoint)
                with patch.dict(os.environ, {"ASSET_DIR": str(root)}), patch(
                    "toolkit.evaluation.restore_model", side_effect=lambda *args, **kwargs: ToyModel()
                ):
                    trained = _draw_model(config, source, 6, 17, 3, "cpu", root / f"{source}.pt")
                    zero = _draw_model(config, f"{source}_zero", 6, 17, 3, "cpu", root / f"{source}_zero.pt")
                self.assertGreater(torch.count_nonzero(trained), 0)
                self.assertEqual(torch.count_nonzero(zero), 0)


if __name__ == "__main__":
    unittest.main()
