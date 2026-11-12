# Do Heavy Tails Help Diffusion?

Camera-ready code for [**Do Heavy Tails Help Diffusion? On the Subtle Trade-off Between Initialization and Training**](https://arxiv.org/pdf/2605.13175), by Hamza Cherkaoui, Hélène Halconruy, and Antonio Ocello (2026).

**Message:** heavy-tailed noise can improve initialization while making reverse dynamics harder to learn. Better tail alignment does not guarantee better generation; inspect both distributional structure and tail coverage.

## Quick example — CPU, no datasets to download

Requires Python 3.10+ and Git. From a cloned checkout:

```bash
make install                 # Create a virtual environment and install dependencies
make example
```

Without Make, the equivalent commands are:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python example.py
```

The example trains DDPM-V and native DLPM on the same 2D heavy-tailed mixture, with matched initial networks and update budgets. It also samples DLPM with every network parameter set to zero, retaining the sampler and noise schedule. It needs no GPU, Slurm, or third-party model checkout.

Open `figures/example/example.png`: the top row compares the central structure, with the fraction outside the shared view reported explicitly; the bottom row compares extreme-event probabilities. `metrics.csv` reports MMD² and coordinate tail-coverage error averaged over the 90%, 95%, 98%, and 99% quantiles (lower is better), with an independent test–test reference. Unbiased MMD² can be slightly negative. The dotted survival line marks one evaluation sample: smaller probabilities are unresolved at this sample size.

The zero-network control shows why producing heavy-tailed samples alone does not establish that the data distribution was learned. The full paper benchmark below uses the paper's configurations and budgets.

Default settings are 2,048 training samples, 128 epochs (1,024 updates per trained model), width 64, depth 2, 64 sampling steps, and 8,192 evaluation samples. For a shorter execution check: `.venv/bin/python example.py --epochs 2 --samples 512`. Raw example samples and metrics are saved in `figures/example/results.pt`.

## Complete paper benchmark

Full reproduction requires a CUDA GPU, the real datasets, and the DLPM/t-EDM source dependencies. Synthetic evaluation uses five million reference and generated samples per method, with substantially larger memory requirements than the example. The supplied launcher targets Jean Zay/Slurm; `make install-jz` retains its module-based installation. It installs the `[dev,data,reproduction]` extras, fetches the third-party sources, and checks the backends. Override `JZ_MODULE`, `SBATCH`, `VENV`, and `ASSET_DIR` for your allocation/environment; the defaults use the authors' Jean Zay setup.

```bash
make install-jz
make dataset
make synth real additionals
# Wait for the training and additional-experiment Slurm jobs to finish.
make evaluate
# Wait for evaluation jobs to finish.
make figure
```

Jobs are submitted asynchronously. `make evaluate` checks that training artifacts exist; `make figure` renders available results and reports incomplete jobs. HRRR uses wet hours only, removing exactly all-zero vectors before the 20k/1k/remaining train/validation/test split. Data preparation accesses public data services; CIFAR preparation also downloads CIFAR-100.

| Experiment | Configuration / entry point |
|---|---|
| Isotropic stable, 150D | `configs/1_synthetic_heavy_tail.yaml` |
| Unbalanced stable mixture, 150D | `configs/2_synthetic_alpha_stable_mixture.yaml` |
| HRRR East / West, 150D | `configs/3_hrrr_east_hourly.yaml`, `configs/4_hrrr_west_hourly.yaml` |
| Wildfire size, 1D | `configs/5_us_wildfire_size.yaml` |
| CIFAR100-LT | `configs/6_cifar100_lt.yaml` |
| Learning curves | `configs/additional/learning_curves.yaml` |
| Native / wrapped DLPM comparison | `python -m toolkit.shariatan_et_al` |

The main benchmark trains DDPM-V, DLPM, t-EDM, and linear Gaussian flow. DDIM reuses DDPM weights; zero-network DLPM/t-EDM and test–test controls are evaluated alongside trained models. Settings and pilot grids are in the configurations. Raw artifacts go to `$ASSET_DIR` (default `$WORK/0_neurips_2026_heavy_tail_dynamics_assets` on Jean Zay); collected plots and tables go to `figures/` and `tables/`, and job logs to `logs/`.

On another GPU machine, install `.[dev,data,reproduction]` and run `python -m toolkit.vendor all`. Run the dataset scripts directly, then use the same Python entry points without Slurm, for example:

```bash
python -m toolkit.training run-all configs/1_synthetic_heavy_tail.yaml
python -m toolkit.evaluation evaluate configs/1_synthetic_heavy_tail.yaml
python -m toolkit.evaluation figure configs/1_synthetic_heavy_tail.yaml
```

Repeat for the six main configurations; additional runs use `python -m toolkit.learning_curves run configs/additional/learning_curves.yaml` and `python -m toolkit.shariatan_et_al`. Regenerate everything with `python -m toolkit.evaluation figure configs/[1-6]_*.yaml --learning-config configs/additional/learning_curves.yaml`.

## Citation

```bibtex
@misc{cherkaoui2026heavy,
  title={Do Heavy Tails Help Diffusion? On the Subtle Trade-off Between Initialization and Training},
  author={Hamza Cherkaoui and Hélène Halconruy and Antonio Ocello},
  year={2026},
  eprint={2605.13175},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2605.13175}
}
```
