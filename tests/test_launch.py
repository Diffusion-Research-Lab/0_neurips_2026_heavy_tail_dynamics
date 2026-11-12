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
    def launch(self, *options, target="additionals"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").symlink_to(ROOT / "configs", target_is_directory=True)
            binary_dir = root / "venv/bin"
            binary_dir.mkdir(parents=True)
            (binary_dir / "python").symlink_to(sys.executable)
            shell_init = root / "shell-init.sh"
            shell_init.write_text('module() { printf "Loading pytorch-gpu/py3/2.8.0\\n  Loading requirement: gcc cuda\\n"; }\n')
            scheduler = root / "sbatch"
            scheduler.write_text('#!/bin/bash\nprintf "%s\\n" "$*"\n')
            scheduler.chmod(0o700)
            command = ["make", "-s", "-f", str(ROOT / "Makefile"), target,
                       f"VENV={root / 'venv'}", f"SBATCH={scheduler}",
                       f"LEARNING_CONFIG={ROOT / 'configs/additional/learning_curves.yaml'}", *options]
            return subprocess.run(command, cwd=root, env={**os.environ, "BASH_ENV": str(shell_init)},
                                  capture_output=True, text=True)

    def test_module_messages_cannot_become_submitted_dimensions(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Loading requirement", result.stderr)
        self.assertNotIn("Loading", result.stdout)
        commands = [shlex.split(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(commands), 11)
        self.assertIn("toolkit.shariatan_et_al", commands[-1])
        pairs = [(int(args[args.index("--dimensions") + 1]), int(args[args.index("--seeds") + 1]))
                 for args in commands[:-1]]
        self.assertEqual(pairs, list(itertools.product((1, 150), range(5))))
        self.assertTrue(all("--time=02:00:00" in args for args in commands))

    def test_malformed_pairs_fail_before_any_job_submission(self):
        result = self.launch("RUN_PYTHON=printf Loading")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid learning-curve dimension/seed list", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_training_and_evaluation_submit_the_expected_jobs_and_limits(self):
        cases = (("synth", 2, "toolkit.training", "01:00:00"),
                 ("real", 4, "toolkit.training", "01:00:00"),
                 ("evaluate", 6, "toolkit.evaluation", "02:00:00"))
        for target, count, module, limit in cases:
            with self.subTest(target=target):
                result = self.launch("RUN_PYTHON=true", target=target)
                self.assertEqual(result.returncode, 0, result.stderr)
                commands = [shlex.split(line) for line in result.stdout.splitlines()]
                self.assertEqual(len(commands), count)
                self.assertTrue(all(f"--time={limit}" in args for args in commands))
                self.assertTrue(all(module in args for args in commands))

    def test_failed_evaluation_preflight_prevents_all_submissions(self):
        result = self.launch("RUN_PYTHON=false", target="evaluate")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")

    def test_one_figure_command_includes_main_results_and_learning_curves(self):
        result = subprocess.run(["make", "-s", "figure", "RUN_PYTHON=echo"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = result.stdout.splitlines()
        self.assertEqual(len(commands), 1)
        self.assertIn("-m toolkit.evaluation figure", commands[0])
        args = shlex.split(commands[0])
        index = args.index("--learning-config")
        self.assertEqual(sum(arg.endswith(".yaml") for arg in args[:index]), 6)
        self.assertEqual(args[index + 1], "configs/additional/learning_curves.yaml")

    def test_install_prepares_all_backends_after_all_package_installs(self):
        result = subprocess.run(["make", "-n", "-f", str(ROOT / "Makefile"), "install-jz"],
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
