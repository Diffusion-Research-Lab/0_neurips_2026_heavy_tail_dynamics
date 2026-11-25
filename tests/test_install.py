"""Exercise module-based installation without downloading packages or submitting jobs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ID = "0_neurips_2026_heavy_tail_dynamics"


class InstallTests(unittest.TestCase):
    def environment(self, root):
        shell_init = root / "shell-init.sh"
        shell_init.write_text("module() { :; }\nconda() { :; }\n")
        env = {**os.environ, "BASH_ENV": str(shell_init), "WORK": str(root / "work"),
               "SCRATCH": str(root / "scratch")}
        for name in ("VENV", "MAKEFLAGS", "MAKEOVERRIDES", "MFLAGS"):
            env.pop(name, None)
        return env

    def test_install_preserves_existing_packages_and_uses_scratch_in_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self.environment(root)
            venv = root / "scratch" / f"{PROJECT_ID}_runtime/venv"
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
            site = venv / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
            marker = site / "existing_package.py"
            marker.write_text("# Keep existing installations.\n")
            checkpoint = root / "work" / f"{PROJECT_ID}_assets/models/checkpoint.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"keep trained weights")
            recorder = root / "record-python"
            calls = root / "calls.jsonl"
            recorder.write_text(f"#!{sys.executable}\nimport json, sys\nwith open({str(calls)!r}, 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n")
            recorder.chmod(0o700)
            result = subprocess.run(["make", "-s", "install", f"PYTHON={recorder}"], cwd=ROOT,
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((venv / "bin/python").is_file())
            self.assertTrue(list(site.glob("pip-*.dist-info/RECORD")))
            self.assertTrue(marker.is_file())
            self.assertIn("include-system-site-packages = true", (venv / "pyvenv.cfg").read_text())
            self.assertEqual(checkpoint.read_bytes(), b"keep trained weights")
            commands = [json.loads(line) for line in calls.read_text().splitlines()]
            self.assertIn(["-m", "pip", "install", "-e", ".[dev,data,reproduction]"], commands)
            self.assertIn(["-m", "toolkit.check_install"], commands)
            self.assertIn(["-m", "toolkit.vendor", "all"], commands)

            binary_dir = root / "bin"
            binary_dir.mkdir()
            scheduler = binary_dir / "srun"
            scheduler.write_text('#!/bin/bash\nprintf "%s\\n" "$2"\n')
            scheduler.chmod(0o700)
            env.update(PATH=f"{binary_dir}:{env['PATH']}", SLURM_CPUS_PER_TASK="2", SLURM_SUBMIT_DIR=str(ROOT))
            result = subprocess.run(["bash", "job.slurm", "-c", "pass"], cwd=ROOT,
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), str(venv / "bin/python"))

    def test_reinstall_rebuilds_a_partially_purged_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self.environment(root)
            venv = root / "scratch" / f"{PROJECT_ID}_runtime/venv"
            venv.mkdir(parents=True)
            stale = venv / "stale-package.dist-info"
            stale.mkdir()
            checkpoint = root / "work" / "checkpoint.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"keep")
            recorder = root / "record-python"
            recorder.write_text("#!/bin/sh\nexit 0\n")
            recorder.chmod(0o700)
            result = subprocess.run(["make", "-s", "reinstall", f"PYTHON={recorder}"], cwd=ROOT,
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(stale.exists())
            self.assertTrue((venv / "pyvenv.cfg").is_file())
            self.assertTrue((venv / "bin/python").is_file())
            self.assertEqual(checkpoint.read_bytes(), b"keep")

    def test_install_refuses_to_use_a_non_venv_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "checkpoint.pt"
            marker.write_bytes(b"keep")
            for target in ("install", "install-jz", "reinstall"):
                with self.subTest(target=target):
                    result = subprocess.run(["make", "-s", target, f"VENV={root}"], cwd=ROOT,
                                            env=self.environment(root), capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Refusing to use a non-venv directory", result.stderr)
                    self.assertEqual(marker.read_bytes(), b"keep")

    def test_reinstall_refuses_empty_paths_and_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "original"
            source.mkdir()
            (source / "pyvenv.cfg").write_text("home = /usr/bin\n")
            marker = source / "checkpoint.pt"
            marker.write_bytes(b"keep")
            link = root / "link"
            link.symlink_to(source, target_is_directory=True)
            for path in ("", str(link), "/"):
                with self.subTest(path=path):
                    result = subprocess.run(["make", "-s", "reinstall", f"VENV={path}"], cwd=ROOT,
                                            env=self.environment(root), capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Refusing to use a non-venv directory", result.stderr)
                    self.assertEqual(marker.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
