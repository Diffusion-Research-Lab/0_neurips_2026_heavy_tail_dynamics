"""Reject unavailable evaluation backends before sampling or fitting a probe."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from toolkit.evaluation import TRAINED_METHODS, check_evaluation, evaluate
from toolkit.vendor import check_tedm, ensure_tedm


class PreflightTests(unittest.TestCase):
    def test_valid_tedm_checkout_is_reused_without_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "physicsnemo"
            root.mkdir()
            with patch("toolkit.vendor.tedm_root", return_value=root), patch(
                    "toolkit.vendor._import_tedm_vendor"), patch("toolkit.vendor.subprocess.run") as download:
                self.assertEqual(ensure_tedm(), root)
                download.assert_not_called()

    def test_incomplete_checkout_is_repaired_and_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "physicsnemo"
            root.mkdir()
            (root / "previous.txt").write_text("old source")

            def download(command, **kwargs):
                staged = Path(command[-1])
                staged.mkdir()
                (staged / "valid.txt").write_text("new source")

            def load(path):
                if not (Path(path) / "valid.txt").exists():
                    raise FileNotFoundError("missing scheduler")

            with patch("toolkit.vendor.tedm_root", return_value=root), patch(
                    "toolkit.vendor.subprocess.run", side_effect=download), patch(
                    "toolkit.vendor._import_tedm_vendor", side_effect=load):
                self.assertEqual(ensure_tedm(), root)
            self.assertEqual((root / "valid.txt").read_text(), "new source")
            backups = list(Path(directory).glob("physicsnemo-backup-*/physicsnemo/previous.txt"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(), "old source")

    def test_failed_replacement_leaves_existing_source_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "physicsnemo"
            root.mkdir()
            (root / "previous.txt").write_text("keep this")
            with patch("toolkit.vendor.tedm_root", return_value=root), patch(
                    "toolkit.vendor.subprocess.run"), patch(
                    "toolkit.vendor._import_tedm_vendor", side_effect=FileNotFoundError("invalid vendor")):
                with self.assertRaises(FileNotFoundError):
                    ensure_tedm()
            self.assertEqual((root / "previous.txt").read_text(), "keep this")

    def test_missing_tedm_source_reports_the_install_command(self):
        with patch("toolkit.vendor._import_tedm_vendor", side_effect=FileNotFoundError("missing source")) as loader:
            with self.assertRaisesRegex(RuntimeError, "make install"):
                check_tedm("/missing/physicsnemo")
        loader.assert_called_once_with("/missing/physicsnemo")

    def test_checkpoint_backend_is_checked_before_any_evaluation_work(self):
        config = {"run": {"name": "preflight"}, "network": {"name": "mlp", "params": {}},
                  "dataset": {"kind": "image"}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ASSET_DIR": directory}), patch(
                "toolkit.evaluation.load_config", return_value=config):
            with self.assertRaisesRegex(FileNotFoundError, "Train ddpm_v first"):
                check_evaluation("unused.yaml")
            for name in TRAINED_METHODS:
                path = Path(directory) / "preflight/models" / name / "checkpoint.pt"
                path.parent.mkdir(parents=True)
                torch.save({"config": config, "model_state": {"weight": torch.zeros(1)},
                            "model_params": {"package_root": "/checkpoint/physicsnemo"}}, path)
            with patch("toolkit.evaluation.check_tedm") as backend:
                check_evaluation("unused.yaml")
                backend.assert_called_once_with("/checkpoint/physicsnemo")
            with patch("toolkit.evaluation.check_tedm", side_effect=RuntimeError("Missing vendor")), patch(
                    "toolkit.evaluation._draw_model") as draw, patch(
                    "toolkit.evaluation._cifar_probe") as probe, patch(
                    "toolkit.evaluation._reference") as reference:
                with self.assertRaisesRegex(RuntimeError, "Missing vendor"):
                    evaluate("unused.yaml")
                draw.assert_not_called()
                probe.assert_not_called()
                reference.assert_not_called()


if __name__ == "__main__":
    unittest.main()
