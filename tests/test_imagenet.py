"""Check ImageNet splits, label mapping, and shared long-tail evaluation."""

import importlib.util
from importlib.resources import files
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from jeanzaydata._dataset import read_rgb_resized

from toolkit.evaluation import METHODS, _image_summary, _imagenet_class_ids, _imagenet_probe, evaluate
from toolkit.plotting import _image_table
from toolkit.training import _load_data, class_prior_weights, load_config


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("imagenet_dataset", ROOT / "datasets/5_imagenet_lt_dataset.py")
imagenet_dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imagenet_dataset)
spec = importlib.util.spec_from_file_location("dataset_checks", ROOT / "datasets/0_check_datasets.py")
dataset_checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset_checks)


class ImageNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_official_annotations_are_subsampled_proportionally_and_partitioned(self):
        root = Path(str(files("jeanzaydata").joinpath("resources/imagenet_lt")))
        records, wnids = imagenet_dataset.prepare_records(root)
        repeated, _ = imagenet_dataset.prepare_records(root)
        self.assertEqual(records, repeated)
        full, _ = imagenet_dataset.prepare_records(root, train_size=115846)
        self.assertEqual(len(full["train"]), 115846)
        expected = {"train": 100000, "val": 20000, "classifier_calibration": 12000,
                    "classifier_validation": 13000, "test": 25000}
        self.assertEqual(len(set(wnids)), 1000)
        seen = set()
        for split, size in expected.items():
            rows = records[split]
            self.assertEqual(len(rows), size)
            paths = {row["relative_path"] for row in rows}
            self.assertEqual(len(paths), size)
            self.assertFalse(seen.intersection(paths))
            seen.update(paths)
            counts = torch.bincount(torch.tensor([row["class_id"] for row in rows]), minlength=1000)
            if split == "train":
                self.assertEqual((int(counts.min()), int(counts.max())), (4, 1105))
                official_counts = torch.bincount(torch.tensor([row["class_id"] for row in full["train"]]), minlength=1000)
                self.assertTrue(((counts - official_counts.double() * 100000 / 115846).abs() < 1).all())
                self.assertTrue(paths <= {row["relative_path"] for row in full["train"]})
            else:
                self.assertTrue((counts == size // 1000).all())
                self.assertEqual(rows, full[split])
            for row in rows:
                self.assertEqual(wnids[row["class_id"]], row["wnid"])
            if split.startswith("classifier") or split == "test":
                self.assertTrue(all(path.startswith("val/") for path in paths))
        payload = {"source": "ImageNet-LT official annotations", "image_size": 64, "class_wnids": wnids,
                   "split_paths": {split: [row["relative_path"] for row in rows] for split, rows in records.items()}}
        pixel = torch.zeros(1, 3, 64, 64, dtype=torch.uint8)
        for split, rows in records.items():
            payload[split] = pixel.expand(len(rows), -1, -1, -1)
            payload[f"{split}_labels"] = torch.tensor([row["class_id"] for row in rows])
        self.assertEqual(dataset_checks.check_imagenet(payload), [])
        payload["split_paths"]["test"][0] = payload["split_paths"]["classifier_calibration"][0]
        self.assertTrue(any("overlapping" in error for error in dataset_checks.check_imagenet(payload)))

    def test_preparation_decodes_rgb_images_and_preserves_labels(self):
        records = {}
        wnids = ["n00000000", "n00000001"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val", "classifier_calibration", "classifier_validation", "test"):
                records[split] = []
                for label, wnid in enumerate(wnids):
                    path = Path(split) / wnid / "image.png"
                    (root / path).parent.mkdir(parents=True)
                    Image.new("RGB", (8, 12), (64, 128, 255)).save(root / path)
                    records[split].append({"relative_path": str(path), "class_id": label, "wnid": wnid})
            output = root / "dataset.pt"
            with patch.object(imagenet_dataset, "prepare_records", return_value=(records, wnids)):
                with self.assertLogs("ImageNet-LT", level="INFO") as messages:
                    imagenet_dataset.build_dataset(root, root, output, workers=2)
                self.assertTrue(any("ETA=" in line for line in messages.output))
            payload = torch.load(output, weights_only=True, mmap=True)
            for split in records:
                self.assertEqual(payload[split].shape, (2, 3, 64, 64))
                self.assertEqual(payload[split].dtype, torch.uint8)
                self.assertEqual(payload[split][0, :, 0, 0].tolist(), [64, 128, 255])
                self.assertEqual(payload[f"{split}_labels"].tolist(), [0, 1])
                self.assertEqual(payload["split_paths"][split], [row["relative_path"] for row in records[split]])
            with patch.object(imagenet_dataset, "prepare_records", return_value=(records, wnids)), patch.object(
                    imagenet_dataset, "read_image", side_effect=AssertionError("Decoded cached image")):
                imagenet_dataset.build_dataset(root, root, output, workers=2)
                output.unlink()
                imagenet_dataset.build_dataset(root, root, output, workers=2)
            restored = torch.load(output, weights_only=True)
            for split in records:
                torch.testing.assert_close(restored[split], payload[split])
            serial_output = root / "serial.pt"
            with patch.object(imagenet_dataset, "prepare_records", return_value=(records, wnids)):
                imagenet_dataset.build_dataset(root, root, serial_output, workers=1)
            serial = torch.load(serial_output, weights_only=True)
            for split in records:
                torch.testing.assert_close(serial[split], restored[split])

    def test_uint8_loader_matches_training_prior_deterministically(self):
        train_labels = torch.tensor([0] * 800 + [1] * 100 + [2] * 100)
        labels = torch.arange(3).repeat_interleave(300)
        levels = torch.tensor([0, 128, 255], dtype=torch.uint8)

        def images(y):
            return levels[y].view(-1, 1, 1, 1).expand(-1, 3, 4, 4).clone()

        payload = {"train": images(train_labels), "train_labels": train_labels,
                   "val": images(labels), "val_labels": labels, "test": images(labels), "test_labels": labels}
        config = {"run": {"name": "toy", "seed": 4},
                  "dataset": {"kind": "image", "file": "toy.pt", "split": {"match_train_prior": True}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "datasets/toy.pt"
            path.parent.mkdir()
            torch.save(payload, path)
            with patch.dict(os.environ, {"ASSET_DIR": directory}):
                first = _load_data(config, torch.float32)
                second = _load_data(config, torch.float32)
            self.assertEqual(len(first[0]), 1000)
            for a, b in zip(first[:3], second[:3]):
                self.assertTrue(torch.equal(a, b))
                self.assertEqual((float(a.min()), float(a.max())), (-1, 1))
            self.assertAlmostEqual(float((first[1][:, 0, 0, 0] == -1).float().mean()), 0.8, delta=0.05)
            self.assertEqual(torch.load(path, weights_only=True)["train"].dtype, torch.uint8)

        weights = class_prior_weights(labels, torch.tensor([800, 100, 100]))
        mass = torch.bincount(labels, weights=weights) / weights.sum()
        torch.testing.assert_close(mass, torch.tensor([0.8, 0.1, 0.1], dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "every training class"):
            class_prior_weights(torch.tensor([0, 1]), torch.tensor([800, 100, 100]))

    def test_direct_uint8_decode_matches_previous_float_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.random.default_rng(4).integers(0, 256, (93, 117, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / "image.jpg")
            actual = imagenet_dataset.read_image({"relative_path": "image.jpg"}, root, 64)
            previous = read_rgb_resized(root / "image.jpg", 64).mul_(255).round_().to(torch.uint8)
            np.testing.assert_array_equal(actual, previous.numpy())

    def test_interrupted_preparation_resumes_and_cache_identity_tracks_settings(self):
        rows = [{"relative_path": f"image{i}.jpg", "class_id": 0, "index": i} for i in range(1002)]

        def decode(row, **kwargs):
            return np.full((3, 4, 4), row["index"] % 256, dtype=np.uint8)

        def interrupted(row, **kwargs):
            if row["index"] >= 1000:
                raise RuntimeError("Interrupted decoding")
            return decode(row)

        with tempfile.TemporaryDirectory() as directory, patch.object(
                imagenet_dataset, "prepare_records", return_value=({"train": rows, "val": [], "test": []}, ["n00000000"])):
            root = Path(directory)
            output = root / "dataset.pt"
            with patch.object(imagenet_dataset, "read_image", side_effect=decode) as reader:
                imagenet_dataset.build_dataset(root, root, output, image_size=4, benchmark=3)
                self.assertEqual(reader.call_count, 3)
                self.assertFalse(output.exists())
                self.assertFalse(output.with_suffix(".cache").exists())
            with patch.object(imagenet_dataset, "read_image", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "Interrupted decoding"):
                    imagenet_dataset.build_dataset(root, root, output, image_size=4)
            self.assertFalse(output.exists())
            self.assertEqual(len(list(output.with_suffix(".cache").glob("*.pt"))), 1)
            with patch.object(imagenet_dataset, "read_image", side_effect=decode) as reader:
                imagenet_dataset.build_dataset(root, root, output, image_size=4)
                self.assertEqual(reader.call_count, 2)
            payload = torch.load(output, weights_only=True)
            self.assertEqual(payload["train"][:, 0, 0, 0].tolist(), [i % 256 for i in range(1002)])
            with patch.object(imagenet_dataset, "read_image", side_effect=decode) as reader:
                imagenet_dataset.build_dataset(root, root, output, image_size=4, seed=1)
                self.assertEqual(reader.call_count, 1002)
            with patch.object(imagenet_dataset, "read_image", side_effect=decode) as reader:
                imagenet_dataset.build_dataset(root, root, output, image_size=4, seed=1, force=True)
                self.assertEqual(reader.call_count, 1002)

    def test_imagenet_preprocessing_matches_real_and_generated_images(self):
        with patch("toolkit.evaluation._ImageNetLabelProbe", return_value=torch.nn.Identity()):
            _, preprocess = _imagenet_probe("cpu")
        raw = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
        generated = raw.float() / 255 * 2 - 1
        real_input = preprocess(raw, "reference")
        generated_input = preprocess(generated, "generated")
        self.assertEqual(real_input.shape, (2, 3, 224, 224))
        torch.testing.assert_close(real_input, generated_input, atol=1e-6, rtol=1e-6)

    def test_shared_evaluation_weights_reference_and_keeps_requested_sample_count(self):
        labels = torch.arange(1000)
        train_labels = torch.cat((labels[:800].repeat_interleave(9), labels[800:]))

        def images(y):
            return torch.stack((y // 256, y % 256, torch.full_like(y, 255)), dim=1).to(torch.uint8)[:, :, None, None]

        payload = {"train_labels": train_labels, "class_wnids": [f"n{1000 - i:08d}" for i in range(1000)]}
        for split in ("val", "classifier_calibration", "classifier_validation", "test"):
            payload[split] = images(labels)
            payload[f"{split}_labels"] = labels

        class ToyProbe(torch.nn.Module):
            def forward(self, x, return_features=False):
                y = (x[:, 0, 0, 0] * 255).round().long() * 256 + (x[:, 1, 0, 0] * 255).round().long()
                logits = torch.zeros(len(x), 1000)
                logits[torch.arange(len(x)), 999 - y] = 20
                features = torch.ones(len(x), 3)
                return (logits, features) if return_features else logits

        def preprocess(x, source):
            return x.float() / 255 if x.dtype == torch.uint8 else (x + 1) / 2

        config = load_config(ROOT / "configs/7_imagenet_lt.yaml")
        config["evaluation"].update({"device": "cpu", "n_samples": len(train_labels)})
        self.assertIsNone(config["pilot"]["n_samples"])
        requested = []

        def draw(config, name, count, *args):
            requested.append((name, count))
            y = torch.zeros(count, dtype=torch.long) if name.endswith("_zero") else train_labels
            return images(y).float() / 255 * 2 - 1

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "datasets" / config["dataset"]["file"]
            path.parent.mkdir()
            torch.save(payload, path)
            with patch.dict(os.environ, {"ASSET_DIR": directory}), patch(
                    "toolkit.evaluation.check_evaluation"), patch(
                    "toolkit.evaluation.load_config", return_value=config), patch(
                    "toolkit.evaluation._imagenet_probe", return_value=(ToyProbe(), preprocess)), patch(
                    "toolkit.evaluation._draw_model", side_effect=draw):
                result_path = evaluate("unused.yaml")
            result = torch.load(result_path, weights_only=True)
            self.assertEqual(requested, [(name, 7400) for name in METHODS])
            self.assertEqual((result["n_reference"], result["n_generated"]), (1000, 7400))
            summary = result["label_metrics"]
            self.assertTrue(summary["rare_recovery_valid"])
            self.assertEqual(summary["accepted_reference_rare"], 200)
            self.assertAlmostEqual(summary["true_rare_mass_pct"], 100 * 200 / 7400)
            self.assertAlmostEqual(summary["methods"]["ddpm_v"]["rare_recovery_pct"], 100)
            self.assertAlmostEqual(summary["methods"]["ddpm_v"]["label_tv_pct"], 0)
            self.assertEqual(summary["methods"]["dlpm_eps_zero"]["rare_recovery_pct"], 0)
            reference = result["label_counts"]["reference"].clone()
            self.assertEqual(_image_summary(result["label_counts"]), summary)
            self.assertTrue(torch.equal(reference, result["label_counts"]["reference"]))
            table = _image_table(config, result, Path(directory))[0].read_text()
            self.assertIn("Rare $\\uparrow$", table)
            self.assertIn("weighted to the training class prior", table)
            self.assertIn("tab:imagenet-label-recovery", table)

        self.assertEqual(_imagenet_class_ids(payload["class_wnids"]).tolist(), list(reversed(range(1000))))
        with self.assertRaises(ValueError):
            _imagenet_class_ids(["n00000000"] * 1000)


if __name__ == "__main__":
    unittest.main()
