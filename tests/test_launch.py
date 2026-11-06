"""Exercise the submission recipe with noisy module output and a fake scheduler."""

import itertools
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    def launch(self, *options):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary_dir = root / "venv/bin"
            binary_dir.mkdir(parents=True)
            (binary_dir / "python").symlink_to(sys.executable)
            shell_init = root / "shell-init.sh"
            shell_init.write_text('module() { printf "Loading pytorch-gpu/py3/2.8.0\\n  Loading requirement: gcc cuda\\n"; }\n')
            scheduler = root / "sbatch"
            scheduler.write_text('#!/bin/bash\nprintf "%s\\n" "$*"\n')
            scheduler.chmod(0o700)
            command = ["make", "-s", "-f", str(ROOT / "Makefile"), "learning-curves",
                       f"VENV={root / 'venv'}", f"ADDITIONAL_SBATCH={scheduler}",
                       f"LEARNING_CONFIG={ROOT / 'configs/additional/learning_curves.yaml'}", *options]
            return subprocess.run(command, cwd=root, env={**os.environ, "BASH_ENV": str(shell_init)},
                                  capture_output=True, text=True)

    def test_module_messages_cannot_become_submitted_dimensions(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Loading requirement", result.stderr)
        self.assertNotIn("Loading", result.stdout)
        commands = [shlex.split(line) for line in result.stdout.splitlines()]
        pairs = [(int(args[args.index("--dimensions") + 1]), int(args[args.index("--seeds") + 1]))
                 for args in commands]
        self.assertEqual(pairs, list(itertools.product((5, 30, 50), range(5))))
        self.assertTrue(all("--time=04:00:00" in args for args in commands))

    def test_malformed_pairs_fail_before_any_job_submission(self):
        result = self.launch("RUN_PYTHON=printf Loading")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid learning-curve dimension/seed list", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_figure_aliases_include_learning_curve_rendering_once(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(["make", "-s", "-f", str(ROOT / "Makefile"), "figure", "figures",
                                     "RUN_PYTHON=echo"], cwd=directory, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = result.stdout.splitlines()
        self.assertEqual(len(commands), 2)
        self.assertIn("-m toolkit.evaluation figure", commands[0])
        self.assertIn("-m toolkit.learning_curves figure", commands[1])

    def test_install_prepares_all_backends_after_all_package_installs(self):
        result = subprocess.run(["make", "-n", "-f", str(ROOT / "Makefile"), "install"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('.[dev,data,reproduction]', result.stdout)
        self.assertGreater(result.stdout.index("-m toolkit.check_install"), result.stdout.rindex("-m pip install"))
        self.assertLess(result.stdout.index("-m toolkit.check_install"), result.stdout.index("-m toolkit.vendor all"))
        self.assertGreater(result.stdout.index("-m toolkit.vendor all"), result.stdout.rindex("-m pip install"))
        self.assertNotIn("install_compat", result.stdout)
        self.assertNotIn("--force-reinstall", result.stdout)
        self.assertNotIn("--target", result.stdout)


if __name__ == "__main__":
    unittest.main()
