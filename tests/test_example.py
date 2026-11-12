"""Exercise the portable example without downloading data or vendor sources."""

from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import tempfile
import unittest

import torch

from example import run_example, target


class ExampleTests(unittest.TestCase):
    def test_target_is_reproducible_and_held_out_draws_are_independent(self):
        first = target(128, 1)
        torch.testing.assert_close(first, target(128, 1), rtol=0, atol=0)
        self.assertFalse(torch.equal(first, target(128, 2)))

    def test_small_cpu_run_saves_samples_metrics_and_figure(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                output = Path(directory)
                metrics = run_example(output, epochs=1, n_samples=128)
                self.assertEqual([row['method'] for row in metrics], ['DDPM-V', 'DLPM', 'DLPM (zero)', 'Test-test'])
                self.assertTrue(all(math.isfinite(row[key]) for row in metrics for key in ('mmd2', 'coordinate_tce')))
                saved = torch.load(output / 'results.pt', weights_only=True)
                self.assertEqual(saved['epochs'], 1)
                self.assertTrue(all(values.shape == (128, 2) for values in saved['samples'].values()))
                self.assertTrue((output / 'metrics.csv').is_file())
                self.assertGreater((output / 'example.png').stat().st_size, 1000)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
