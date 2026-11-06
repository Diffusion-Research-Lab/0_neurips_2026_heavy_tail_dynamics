# Heavy Tail Dynamics

Diffusion and flow benchmarks on heavy-tailed data, CIFAR100-LT, and ImageNet-LT; settings are in `configs/`.
On Jean Zay: `make install` installs and verifies all backends under `$WORK` (`make reinstall` rebuilds the venv); then `make dataset`, then `make synth real shariatan learning-curves`.
After main training succeeds: `make evaluate`; after evaluation and learning curves finish: `make figure` (or `make figures`) renders everything.
