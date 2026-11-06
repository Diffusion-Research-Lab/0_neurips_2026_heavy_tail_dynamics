SHELL := /bin/bash
.DEFAULT_GOAL := install

JZ_MODULE ?= pytorch-gpu/py3/2.8.0
PROJECT_ID := 0_neurips_2026_heavy_tail_dynamics
ASSET_DIR ?= $(if $(WORK),$(WORK)/$(PROJECT_ID)_assets,$(CURDIR)/.assets)
JEANZAY_DATA ?= $(if $(WORK),$(WORK)/jz_datasets,$(CURDIR)/.jz_datasets)
VENV ?= $(if $(WORK),$(WORK)/$(PROJECT_ID)_runtime/venv,$(CURDIR)/.venv)
VENV_FLAGS :=
PYTHON := $(VENV)/bin/python
LOCAL_PYTHON ?= python3
RUN_PYTHON = module load "$(JZ_MODULE)" >&2 && ASSET_DIR="$(ASSET_DIR)" JEANZAY_DATA="$(JEANZAY_DATA)" "$(PYTHON)"
export JZ_MODULE ASSET_DIR JEANZAY_DATA VENV

SYNTH_CONFIGS := configs/1_synthetic_heavy_tail.yaml configs/2_synthetic_alpha_stable_mixture.yaml
REAL_CONFIGS := configs/3_hrrr_east_hourly.yaml configs/4_hrrr_west_hourly.yaml \
	configs/5_us_wildfire_size.yaml configs/6_cifar100_lt.yaml configs/7_imagenet_lt.yaml
CONFIGS := $(SYNTH_CONFIGS) $(REAL_CONFIGS)

GPU_ACCOUNT ?= jcx@v100
SBATCH ?= sbatch --account="$(GPU_ACCOUNT)" --partition=gpu_p13 --qos=qos_gpu-t4
RUN_TIME ?= 20:00:00
IMAGE_RUN_TIME ?= 20:00:00
EVALUATE_TIME ?= 10:00:00
IMAGENET_SBATCH ?= sbatch --account="$(GPU_ACCOUNT)" --partition=gpu_p13 --qos=qos_gpu-t4
IMAGENET_RUN_TIME ?= 20:00:00
IMAGENET_EVALUATE_TIME ?= 10:00:00
IMAGENET_WORKERS ?= 4
IMAGENET_BENCHMARK_SAMPLES ?= 200
ADDITIONAL_SBATCH ?= sbatch --account="$(GPU_ACCOUNT)" --partition=gpu_p13 --qos=qos_gpu-t4
SHARIATAN_TIME ?= 04:00:00
LEARNING_TIME ?= 04:00:00
LEARNING_CONFIG ?= configs/additional/learning_curves.yaml
REMOTE_HOST ?= jz
REMOTE_WORK ?= /lustre/fswork/projects/rech/jcx/uor49lv
REMOTE_BASE ?= $(REMOTE_WORK)/src/Diffusion-Research-Lab
REMOTE_ASSET_DIR ?= $(REMOTE_WORK)/$(PROJECT_ID)_assets
RUN_NAMES := synthetic_heavy_tail synthetic_alpha_stable_mixture hrrr_east_hourly_nonzero hrrr_west_hourly_nonzero us_wildfire_size cifar100_lt imagenet_lt_100k
METRIC_PATHS := $(addsuffix /evaluation/metrics.pt,$(RUN_NAMES))

.PHONY: install reinstall dataset dataset-hrrr dataset-cifar dataset-imagenet benchmark-imagenet synth real imagenet evaluate evaluate-imagenet figure figures polish send shariatan learning-curves figure-learning-curves

reinstall: VENV_FLAGS := --clear
install reinstall:
	set -e; \
	if [[ -e "$(VENV)" && ! -f "$(VENV)/pyvenv.cfg" ]]; then \
		printf 'Refusing to use a non-venv directory: %s\n' "$(VENV)" >&2; exit 1; \
	fi; \
	module purge || true; \
	conda deactivate 2>/dev/null || true; \
	module load "$(JZ_MODULE)"; \
	python -m venv $(VENV_FLAGS) --system-site-packages "$(VENV)"; \
	"$(PYTHON)" -m pip install --upgrade "pip<25.1"; \
	"$(PYTHON)" -m pip install --upgrade -e ".[dev,data,reproduction]"; \
	"$(PYTHON)" -m toolkit.check_install; \
	"$(PYTHON)" -m toolkit.vendor all
	$(RUN_PYTHON) -m flake8 --ignore E501 toolkit datasets tests
	$(RUN_PYTHON) -m compileall -q toolkit datasets tests
	$(RUN_PYTHON) -m unittest discover -s tests -v
	bash -n job.slurm

shariatan:
	@mkdir -p logs
	$(ADDITIONAL_SBATCH) --time="$(SHARIATAN_TIME)" --job-name=shariatan \
		--output="$(CURDIR)/logs/%x_%j.log" --error="$(CURDIR)/logs/%x_%j.log" \
		job.slurm -m toolkit.shariatan_et_al

learning-curves:
	@mkdir -p logs
	@set -e; pairs=$$($(RUN_PYTHON) -c 'import itertools, sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print(" ".join(f"{d}:{s}" for d, s in itertools.product(c["dimensions"], c["run"]["seeds"])))' "$(LEARNING_CONFIG)"); \
	if [[ ! "$$pairs" =~ ^[0-9]+:[0-9]+([[:space:]]+[0-9]+:[0-9]+)*$$ ]]; then \
		printf 'Invalid learning-curve dimension/seed list: %s\n' "$$pairs" >&2; exit 1; \
	fi; \
	for pair in $$pairs; do \
		dim="$${pair%:*}"; seed="$${pair#*:}"; \
		$(ADDITIONAL_SBATCH) --time="$(LEARNING_TIME)" --job-name="learning_d$${dim}_s$${seed}" \
			--output="$(CURDIR)/logs/%x_%j.log" --error="$(CURDIR)/logs/%x_%j.log" \
			job.slurm -m toolkit.learning_curves run "$(LEARNING_CONFIG)" --dimensions "$$dim" --seeds "$$seed"; \
	done

figure-learning-curves:
	$(RUN_PYTHON) -m toolkit.learning_curves figure "$(LEARNING_CONFIG)"

dataset: dataset-hrrr dataset-cifar dataset-imagenet
	@mkdir -p "$(ASSET_DIR)/datasets"
	$(RUN_PYTHON) datasets/3_us_wildfire_size_dataset.py
	$(RUN_PYTHON) datasets/0_check_datasets.py --root "$(ASSET_DIR)/datasets"

dataset-hrrr:
	$(RUN_PYTHON) datasets/1_hrrr_east_tabular_dataset.py
	$(RUN_PYTHON) datasets/2_hrrr_west_tabular_dataset.py
	$(RUN_PYTHON) datasets/0_check_datasets.py --root "$(ASSET_DIR)/datasets" --datasets HRRR-east HRRR-west

dataset-cifar:
	@mkdir -p "$(ASSET_DIR)/datasets"
	$(RUN_PYTHON) -m jeanzaydata init cifar100_lt
	$(RUN_PYTHON) datasets/4_cifar100_lt_dataset.py

dataset-imagenet:
	$(RUN_PYTHON) -m jeanzaydata init imagenet_lt
	$(RUN_PYTHON) datasets/5_imagenet_lt_dataset.py --workers "$(IMAGENET_WORKERS)"
	$(RUN_PYTHON) datasets/0_check_datasets.py --root "$(ASSET_DIR)/datasets" --datasets ImageNet
	$(RUN_PYTHON) -c 'from torchvision.models import ResNet50_Weights; ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=True, check_hash=True)'

benchmark-imagenet:
	$(RUN_PYTHON) -m jeanzaydata init imagenet_lt
	$(RUN_PYTHON) datasets/5_imagenet_lt_dataset.py --workers "$(IMAGENET_WORKERS)" --benchmark "$(IMAGENET_BENCHMARK_SAMPLES)"

synth: CONFIGS := $(SYNTH_CONFIGS)
real: CONFIGS := $(REAL_CONFIGS)
imagenet: CONFIGS := configs/7_imagenet_lt.yaml
synth real imagenet:
	@mkdir -p logs
	@set -e; for config in $(CONFIGS); do \
		name="$${config##*/}"; name="$${name%.yaml}"; \
		if [[ "$$config" == "configs/7_imagenet_lt.yaml" ]]; then \
			for model in ddpm_v dlpm_eps tedm_origin gaussian_flow_linear; do \
				$(IMAGENET_SBATCH) --time="$(IMAGENET_RUN_TIME)" --job-name="$${name}_$${model}_run" \
					--output="$(CURDIR)/logs/%x_%j.log" --error="$(CURDIR)/logs/%x_%j.log" \
					job.slurm -m toolkit.training run "$$config" --model "$$model"; \
			done; \
			continue; \
		fi; \
		time="$(RUN_TIME)"; \
		if [[ "$$config" == "configs/6_cifar100_lt.yaml" ]]; then time="$(IMAGE_RUN_TIME)"; fi; \
		$(SBATCH) --time="$$time" --job-name="$${name}_run" \
			--output="$(CURDIR)/logs/%x_%j.log" --error="$(CURDIR)/logs/%x_%j.log" \
			job.slurm -m toolkit.training run-all "$$config"; \
	done

evaluate-imagenet: CONFIGS := configs/7_imagenet_lt.yaml
evaluate evaluate-imagenet:
	$(RUN_PYTHON) -m toolkit.evaluation check $(CONFIGS)
	@mkdir -p logs
	@set -e; for config in $(CONFIGS); do \
		name="$${config##*/}"; name="$${name%.yaml}"; \
		submit=( $(SBATCH) ); time="$(EVALUATE_TIME)"; \
		if [[ "$$config" == "configs/7_imagenet_lt.yaml" ]]; then \
			submit=( $(IMAGENET_SBATCH) ); time="$(IMAGENET_EVALUATE_TIME)"; \
		fi; \
		"$${submit[@]}" --time="$$time" --job-name="$${name}_eval" \
			--output="$(CURDIR)/logs/%x_%j.log" --error="$(CURDIR)/logs/%x_%j.log" \
			job.slurm -m toolkit.evaluation evaluate "$$config"; \
	done

figure:
	$(RUN_PYTHON) -m toolkit.evaluation figure $(CONFIGS)
	$(RUN_PYTHON) -m toolkit.learning_curves figure "$(LEARNING_CONFIG)"

figures: figure

polish:
	mkdir -p _tmp
	printf '%s\n' $(METRIC_PATHS) | rsync -avh --files-from=- "$(REMOTE_HOST):$(REMOTE_ASSET_DIR)/" _tmp/
	ASSET_DIR="$(CURDIR)/_tmp" PYTHONPATH=../gendynamics "$(LOCAL_PYTHON)" -m toolkit.evaluation figure $(CONFIGS)
	set -e; for pdf in figures/*.pdf; do pdfcrop "$$pdf" "$$pdf"; done

send:
	ssh "$(REMOTE_HOST)" "mkdir -p '$(REMOTE_BASE)'"
	rsync -avh --exclude ".git/" --exclude ".gitignore" --exclude "__pycache__/" \
		--exclude "*.py[cod]" --exclude "*.pt" --exclude ".venv/" --exclude ".assets/" \
		--exclude "*.egg-info/" --exclude "_results/" --exclude "_figures/" --exclude "figures/" \
		--exclude "_tables/" --exclude "tables/" \
		--exclude "logs/" ./ "$(REMOTE_HOST):$(REMOTE_BASE)/$(PROJECT_ID)/"
