"""Check exact-zero filtering, exhaustive HRRR splits, and near-zero diagnostics."""

import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hrrr_hourly_common", ROOT / "datasets/hrrr_hourly_common.py")
hrrr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hrrr)
spec = importlib.util.spec_from_file_location("dataset_checks", ROOT / "datasets/0_check_datasets.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
spec = importlib.util.spec_from_file_location("hrrr_inspection", ROOT / "datasets/6_inspect_hrrr.py")
inspection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspection)


class HRRRTests(unittest.TestCase):
    def setUp(self):
        self.values = np.random.default_rng(0).uniform(0, 1, (12, 150)).astype(np.float32)
        self.values[:2] = 0
        self.values[2] = 0
        self.values[2, 0] = 1e-30
        self.values[3, 0] = np.nan
        self.hours = np.arange(hrrr.START, hrrr.START + np.timedelta64(12, "h"), np.timedelta64(1, "h"))

    def split(self):
        with patch.object(hrrr, "N_TRAIN", 3), patch.object(hrrr, "N_VAL", 2):
            return hrrr.split_nonzero_hours(self.values, self.hours)

    def test_filter_is_exact_and_all_remaining_hours_enter_test(self):
        payload = self.split()
        repeated = self.split()
        self.assertEqual((payload["complete_hours"], payload["zero_hours"], payload["nonzero_hours"]), (11, 2, 9))
        self.assertEqual([len(payload[key]) for key in ("train", "val", "test")], [3, 2, 4])
        all_times = []
        for key in ("train", "val", "test"):
            self.assertTrue(torch.equal(payload[key], repeated[key]))
            self.assertFalse((payload[key] == 0).all(dim=1).any())
            timestamps = payload["hour_time_ns"][key]
            all_times.append(timestamps)
            indices = ((timestamps.numpy().astype("datetime64[ns]") - self.hours[0]) / np.timedelta64(1, "h")).astype(int)
            np.testing.assert_array_equal(payload[key].numpy(), self.values[indices])
        all_times = torch.cat(all_times)
        self.assertEqual(len(all_times.unique()), 9)
        expected = self.hours[[2, *range(4, 12)]].astype("datetime64[ns]").astype(np.int64)
        self.assertEqual(set(all_times.tolist()), set(expected.tolist()))
        self.assertTrue((torch.cat([payload[key] for key in ("train", "val", "test")])[:, 0] == 1e-30).any())

    def test_invalid_precipitation_and_insufficient_nonzero_hours_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "nonempty test"):
            hrrr.split_nonzero_hours(self.values, self.hours)
        self.values[4, 0] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.split()
        self.values[4, 0] = 1
        self.hours[4] = self.hours[5]
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.split()

    def test_health_check_accepts_variable_test_size_and_rejects_zero_rows(self):
        payload = self.split()
        payload.update({"region": "east", "source": "noaa-hrrr-analysis", "units": "mm / hour",
                        "cities": [f"city{i}" for i in range(150)],
                        "city_lat_lon": torch.tensor([[35.0, -80.0]]).expand(150, 2),
                        "city_grid_xy": torch.arange(300).reshape(150, 2)})
        with patch.object(checks, "HRRR_COUNTS", {"train": 3, "val": 2}):
            self.assertEqual(checks.check_hrrr("east", payload), [])
            payload["test"][0].zero_()
            self.assertTrue(any("all-zero" in error for error in checks.check_hrrr("east", payload)))
            payload["nonzero_hours"] += 1
            self.assertTrue(any("inconsistent" in error for error in checks.check_hrrr("east", payload)))

    def test_diagnostic_distinguishes_tiny_vectors_from_exact_zeros(self):
        x = torch.zeros(4, 150)
        x[1:, 0] = torch.tensor([1e-30, 0.05, 2.0])
        data = {"train": x[:2], "val": x[2:3], "test": x[3:], "region": "east", "units": "mm / hour"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hrrr.pt"
            torch.save(data, path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                inspection.inspect_dataset(path)
        report = output.getvalue()
        self.assertIn("25.0000%", report)
        self.assertIn("Nonzero rows: 3", report)
        self.assertIn("1e-30", report)
        self.assertIn("33.3333%", report)
        self.assertIn("66.6667%", report)


if __name__ == "__main__":
    unittest.main()
