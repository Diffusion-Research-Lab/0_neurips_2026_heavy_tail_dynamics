"""A CPU example: heavy-tailed samples need not reproduce the data's structure."""

import argparse
from copy import deepcopy
import csv
import logging
from pathlib import Path

import torch
from gendynamics._noise import sample_unbalanced_highdim_alpha_stable_mixture
from gendynamics.diffusion import DDPMV, DLPMEps
from gendynamics.metrics import mmd_rbf, mmd_reference_gamma, tail_coverage_curve, tail_coverage_reference
from gendynamics.nn import MLPModel
from gendynamics.training import train

from toolkit.plotting import plot_example
from toolkit.runtime import set_seed


def target(count, seed):
    set_seed(seed)
    return sample_unbalanced_highdim_alpha_stable_mixture(
        count, dim=2, alpha=1.7, n_modes=4, rank=2, mean_scale=3.0, base_scale=0.4,
        imbalance_tau=0.5, anisotropy=0.5, structure_seed=0)


def run_example(output=Path('figures/example'), epochs=128, n_samples=8192):
    if epochs < 1 or n_samples < 128:
        raise ValueError('Use positive epochs and at least 128 evaluation samples.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data, reference, independent = target(2048, 0), target(n_samples, 1), target(n_samples, 2)
    set_seed(3)
    initial = MLPModel(dim=2, width=64, depth=2, time_dim=32)
    models = {'DDPM-V': DDPMV(deepcopy(initial), dim=2, n_steps=64, sigma_max=2.0),
              'DLPM': DLPMEps(deepcopy(initial), dim=2, n_steps=64, alpha=1.8)}
    samples = {'Reference': reference}
    for name, model in models.items():
        logging.info('%s | training on CPU | epochs=%d | updates=%d', name, epochs, epochs * 8)
        set_seed(4)
        train(model, data, n_epochs=epochs, batch_size=256, lr=1e-3, weight_decay=1e-6,
              grad_clip_norm=5.0, warmup_steps=min(32, epochs), freq_logging=max(1, epochs // 4))
        set_seed(5)
        with torch.inference_mode():
            samples[name] = torch.cat([model.sample(min(1024, n_samples - start)) for start in range(0, n_samples, 1024)])
    control = DLPMEps(deepcopy(initial), dim=2, n_steps=64, alpha=1.8)
    with torch.no_grad():
        for parameter in control._net.parameters():
            parameter.zero_()
    set_seed(5)
    with torch.inference_mode():
        samples['DLPM (zero)'] = torch.cat([control.sample(min(1024, n_samples - start)) for start in range(0, n_samples, 1024)])
    samples['Test-test'] = independent
    if any(not torch.isfinite(values).all() for values in samples.values()):
        raise FloatingPointError('Nonfinite generated samples; inspect training before interpreting the example.')
    cache = tail_coverage_reference(reference, torch.tensor([0.1, 0.05, 0.02, 0.01]), absolute=True)
    gamma = mmd_reference_gamma(data[:1024])
    metrics = [{'method': name, 'mmd2': mmd_rbf(reference[:1024], values[:1024], gamma=gamma, estimator='unbiased'),
                'coordinate_tce': float(tail_coverage_curve(values, cache, absolute=True).mean())}
               for name, values in samples.items() if name != 'Reference']
    with (output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    torch.save({'samples': samples, 'metrics': metrics, 'epochs': epochs}, output / 'results.pt')
    plot_example(samples, output / 'example.png')
    print('\nMethod                  MMD² ↓    Coordinate TCE ↓ (90–99%)')
    for row in metrics:
        print(f"{row['method']:<22} {row['mmd2']:>9.4g} {row['coordinate_tce']:>16.4g}")
    print(f'\nSaved {output / "example.png"} and metrics.csv.')
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=128)
    parser.add_argument('--samples', type=int, default=8192)
    parser.add_argument('--output', type=Path, default=Path('figures/example'))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s', datefmt='%H:%M:%S')
    torch.set_num_threads(4)
    run_example(args.output, args.epochs, args.samples)
