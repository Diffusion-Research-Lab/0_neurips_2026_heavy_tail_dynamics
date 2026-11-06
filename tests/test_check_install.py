"""Reject incompatible installed data packages before benchmark execution."""

import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from toolkit.check_install import check


class CheckInstallTests(unittest.TestCase):
    def test_missing_dataset_module_reports_package_origin(self):
        original_import = importlib.import_module

        def import_module(name):
            if name == "jeanzaydata._dataset":
                raise ModuleNotFoundError("No module named 'jeanzaydata._dataset'")
            return original_import(name)

        with patch("toolkit.check_install.importlib.import_module", side_effect=import_module):
            with self.assertLogs("toolkit.check_install", level="INFO") as messages:
                with self.assertRaisesRegex(RuntimeError, r"jeanzaydata\._dataset.*make install"):
                    check()
        self.assertTrue(any("jeanzaydata imported from" in message for message in messages.output))

    def test_missing_bundled_annotations_fail_the_install_check(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("toolkit.check_install.files", return_value=Path(directory)):
                with self.assertRaisesRegex(FileNotFoundError, "ImageNet_LT_train.txt"):
                    check()


if __name__ == "__main__":
    unittest.main()
