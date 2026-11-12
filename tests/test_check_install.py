"""Reject incompatible installed data packages before benchmark execution."""

import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from toolkit.check_install import check


class CheckInstallTests(unittest.TestCase):
    def test_missing_cifar_module_reports_package_origin(self):
        original_import = importlib.import_module

        def import_module(name):
            if name == "jeanzaydata._cifar100_lt":
                raise ModuleNotFoundError("No module named 'jeanzaydata._cifar100_lt'")
            return original_import(name)

        with patch("toolkit.check_install.importlib.import_module", side_effect=import_module):
            with self.assertLogs("toolkit.check_install", level="INFO") as messages:
                with self.assertRaisesRegex(RuntimeError, r"jeanzaydata\._cifar100_lt.*make install"):
                    check()
        self.assertTrue(any("jeanzaydata imported from" in message for message in messages.output))

    def test_missing_cifar_loader_reports_the_incompatible_module(self):
        original_import = importlib.import_module

        def import_module(name):
            if name == "jeanzaydata._cifar100_lt":
                return SimpleNamespace(__file__="/broken/cifar.py")
            return original_import(name)

        with patch("toolkit.check_install.importlib.import_module", side_effect=import_module):
            with self.assertRaisesRegex(RuntimeError, "load_cifar100_lt_arrays.*broken/cifar.py"):
                check()


if __name__ == "__main__":
    unittest.main()
