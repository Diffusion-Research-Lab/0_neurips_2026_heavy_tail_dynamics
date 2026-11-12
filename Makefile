SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.ONESHELL:
.DEFAULT_GOAL := install

JZ_MODULE ?= pytorch-gpu/py3/2.8.0
PROJECT_ID := 0_neurips_2026_heavy_tail_dynamics
ASSET_DIR ?= $(if $(WORK),$(WORK)/$(PROJECT_ID)_assets,$(CURDIR)/.assets)
JEANZAY_DATA ?= $(if $(WORK),$(WORK)/jz_datasets,$(CURDIR)/.jz_datasets)
VENV ?= $(if $(WORK),$(WORK)/$(PROJECT_ID)_runtime/venv,$(CURDIR)/.venv)
PYTHON := $(VENV)/bin/python
LOCAL_PYTHON ?= python3
RUN_PYTHON = module load "$(JZ_MODULE)" >&2 && "$(PYTHON)"
export JZ_MODULE ASSET_DIR JEANZAY_DATA VENV

CONFIGS := $(wildcard configs/[1-6]_*.yaml)

SBATCH ?= sbatch --account=jcx@v100 --partition=gpu_p13 --qos=qos_gpu-t4 \
	--output="$(CURDIR)/logs/%x_%j.log" --error="$(CURDIR)/logs/%x_%j.log"
RUN_TIME ?= 01:00:00
EVALUATE_TIME ?= 02:00:00
ADDITIONAL_TIME ?= 02:00:00
LEARNING_CONFIG ?= configs/additional/learning_curves.yaml
REMOTE_HOST ?= jz
REMOTE_BASE ?= /lustre/fswork/projects/rech/jcx/uor49lv/src/Diffusion-Research-Lab

.PHONY: install install-jz example dataset synth real evaluate figure send additionals

install:
	if [[ -e "$(VENV)" && ! -f "$(VENV)/pyvenv.cfg" ]]; then
		printf 'Refusing to use a non-venv directory: %s\n' "$(VENV)" >&2; exit 1
	fi
	"$(LOCAL_PYTHON)" -m venv "$(VENV)"
	"$(PYTHON)" -m pip install -e .

example:
	"$(PYTHON)" example.py

install-jz:
	if [[ -e "$(VENV)" && ! -f "$(VENV)/pyvenv.cfg" ]]; then
		printf 'Refusing to use a non-venv directory: %s\n' "$(VENV)" >&2; exit 1
	fi
	module purge || true
	conda deactivate 2>/dev/null || true
	module load "$(JZ_MODULE)"
	python -m venv --system-site-packages "$(VENV)"
	"$(PYTHON)" -m pip install --upgrade "pip<25.1"
	"$(PYTHON)" -m pip install --upgrade -e ".[dev,data,reproduction]"
	"$(PYTHON)" -m toolkit.check_install
	"$(PYTHON)" -m toolkit.vendor all
	"$(PYTHON)" -m flake8 --ignore E501 toolkit datasets tests
	"$(PYTHON)" -m compileall -q toolkit datasets tests
	"$(PYTHON)" -m unittest discover -s tests -v
	bash -n job.slurm

additionals:
	@mkdir -p logs
	pairs=$$($(RUN_PYTHON) -c 'import itertools, sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print(" ".join(f"{d}:{s}" for d, s in itertools.product(c["dimensions"], c["run"]["seeds"])))' "$(LEARNING_CONFIG)")
	if [[ ! "$$pairs" =~ ^[0-9]+:[0-9]+([[:space:]]+[0-9]+:[0-9]+)*$$ ]]; then
		printf 'Invalid learning-curve dimension/seed list: %s\n' "$$pairs" >&2; exit 1
	fi
	for pair in $$pairs; do
		dim="$${pair%:*}"; seed="$${pair#*:}"
		$(SBATCH) --time="$(ADDITIONAL_TIME)" --job-name="learning_d$${dim}_s$${seed}" \
			job.slurm -m toolkit.learning_curves run "$(LEARNING_CONFIG)" --dimensions "$$dim" --seeds "$$seed"
	done
	$(SBATCH) --time="$(ADDITIONAL_TIME)" --job-name=shariatan job.slurm -m toolkit.shariatan_et_al

dataset:
	@mkdir -p "$(ASSET_DIR)/datasets"
	$(RUN_PYTHON) datasets/1_hrrr_east_tabular_dataset.py
	$(RUN_PYTHON) datasets/2_hrrr_west_tabular_dataset.py
	$(RUN_PYTHON) datasets/3_us_wildfire_size_dataset.py
	$(RUN_PYTHON) -m jeanzaydata init cifar100_lt
	$(RUN_PYTHON) datasets/4_cifar100_lt_dataset.py
	$(RUN_PYTHON) datasets/0_check_datasets.py --root "$(ASSET_DIR)/datasets"

synth: CONFIGS := $(wildcard configs/[12]_*.yaml)
real: CONFIGS := $(wildcard configs/[3-6]_*.yaml)
synth real evaluate:
	@mkdir -p logs
	if [[ "$@" == evaluate ]]; then
		$(RUN_PYTHON) -m toolkit.evaluation check $(CONFIGS)
	fi
	for config in $(CONFIGS); do
		name="$${config##*/}"; name="$${name%.yaml}"
		if [[ "$@" == evaluate ]]; then
			$(SBATCH) --time="$(EVALUATE_TIME)" --job-name="$${name}_eval" job.slurm -m toolkit.evaluation evaluate "$$config"
		else
			$(SBATCH) --time="$(RUN_TIME)" --job-name="$${name}_run" job.slurm -m toolkit.training run-all "$$config"
		fi
	done

figure:
	$(RUN_PYTHON) -m toolkit.evaluation figure $(CONFIGS) --learning-config "$(LEARNING_CONFIG)"

send:
	ssh "$(REMOTE_HOST)" "mkdir -p '$(REMOTE_BASE)'"
	rsync -avh --exclude ".git/" --exclude ".gitignore" --exclude "__pycache__/" \
		--exclude "*.py[cod]" --exclude "*.pt" --exclude ".venv/" --exclude ".assets/" \
		--exclude "*.egg-info/" --exclude "_results/" --exclude "_figures/" --exclude "figures/" \
		--exclude "_tables/" --exclude "tables/" \
		--exclude "logs/" ./ "$(REMOTE_HOST):$(REMOTE_BASE)/$(PROJECT_ID)/"
