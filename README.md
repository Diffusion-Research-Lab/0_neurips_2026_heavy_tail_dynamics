# Heavy Tail Dynamics

Diffusion and flow benchmarks on heavy-tailed data and CIFAR100-LT; settings are in `configs/`. HRRR uses only wet hours: remove exactly all-zero vectors before splitting into 20k train, 1k validation, and all remaining hours for testing.
On Jean Zay: `make install` installs and verifies all backends under `$WORK`; then `make dataset`, then `make synth real additionals` (learning curves and Shariatian).
After training succeeds: `make evaluate` evaluates the main benchmarks; `make figure` renders completed results and learning curves, reporting unfinished learning curves without blocking the available plots.
