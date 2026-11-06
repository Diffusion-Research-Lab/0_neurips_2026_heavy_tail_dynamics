"""Generate endpoints, score tabular distributions, and inspect long-tailed image labels."""

import argparse
from functools import partial
import json
import logging
import shutil
from pathlib import Path

import torch
from gendynamics._noise import sample_scaled_isotropic_alpha_stable, sample_unbalanced_highdim_alpha_stable_mixture
from gendynamics.metrics import (maximum_event, mmd_rbf, mmd_reference_gamma, tail_coverage_area,
                                 tail_coverage_curve, tail_coverage_reference)

from .artifacts import _sha256
from .runtime import set_seed
from .training import _dataset_path, _write_json, benchmark_root, class_prior_weights, load_config, restore_model
from .vendor import check_tedm


LOGGER = logging.getLogger(__name__)
TRAINED_METHODS = ("ddpm_v", "dlpm_eps", "tedm_origin", "gaussian_flow_linear")
ZERO_METHODS = ("dlpm_eps_zero", "tedm_origin_zero")
METHODS = ("ddpm_v", "ddim_v", *TRAINED_METHODS[1:], *ZERO_METHODS)
LABELS = {
    "ddpm_v": "DDPM-V",
    "ddim_v": "DDIM-V",
    "dlpm_eps": "DLPM-Eps",
    "dlpm_eps_zero": "DLPM-Eps (zero)",
    "tedm_origin": "t-EDM",
    "tedm_origin_zero": "t-EDM (zero)",
    "gaussian_flow_linear": "Linear Gaussian flow",
    "test_test": "Test-test",
}


def _reference(config, count: int, seed: int) -> torch.Tensor:
    dataset = config["dataset"]
    if dataset["kind"] != "synthetic":
        return torch.load(_dataset_path(config), map_location="cpu", weights_only=True)["test"][:count].float()

    params = dict(dataset["params"])
    name = dataset["name"]
    set_seed(seed)
    if name == "alpha_stable":
        sampler = sample_scaled_isotropic_alpha_stable
    elif name == "unbalanced_highdim_alpha_stable_mixture":
        sampler = sample_unbalanced_highdim_alpha_stable_mixture
    else:
        raise ValueError(f"Unsupported synthetic reference: {name!r}")
    sampler = partial(sampler, **{k: v for k, v in params.items() if k != "n_samples"},
                      device="cpu", dtype=torch.float32)
    batch_size = 250_000
    chunks = []
    for start in range(0, count, batch_size):
        n = min(batch_size, count - start)
        chunks.append(sampler(n))
        if start + n == count or (start + n) % 1_000_000 == 0:
            LOGGER.info("sampling | synthetic reference | %s/%s", f"{start + n:,}", f"{count:,}")
    samples = torch.cat(chunks)
    if not torch.isfinite(samples).all():
        raise ValueError("Synthetic reference contains nonfinite values")
    return samples


@torch.inference_mode()
def _draw_model(config, model_name: str, count: int, seed: int, batch_size: int, device: str,
                endpoint_path: Path) -> torch.Tensor:
    if count < 1 or batch_size < 1:
        raise ValueError("Sample count and batch size must be positive")
    source_name = "ddpm_v" if model_name == "ddim_v" else model_name.removesuffix("_zero")
    checkpoint_path = benchmark_root(config) / "models" / source_name / "checkpoint.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Train {source_name} first: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "network" in config and checkpoint["config"]["network"] != config["network"]:
        raise ValueError(f"Checkpoint uses an outdated network; rerun pilot and training: {checkpoint_path}")
    identity = {"checkpoint_sha256": _sha256(checkpoint_path), "method": model_name,
                "seed": seed, "count": count, "batch_size": batch_size, "device": str(device)}
    metadata_path = endpoint_path.with_suffix(".json")
    if endpoint_path.is_file() and metadata_path.is_file() and json.loads(metadata_path.read_text()) == identity:
        samples = torch.load(endpoint_path, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(samples, torch.Tensor) and len(samples) == count and torch.isfinite(samples).all():
            LOGGER.info("reuse endpoints | %s | n=%s", model_name, f"{count:,}")
            return samples

    model = restore_model(checkpoint, device=device, **({"sampler": "ddim"} if model_name == "ddim_v" else {}))
    if model_name in ZERO_METHODS:
        with torch.no_grad():
            for parameter in model._net.parameters():
                parameter.zero_()
    set_seed(seed)
    batches = []
    for start in range(0, count, batch_size):
        n = min(batch_size, count - start)
        sample = model.sample(n).float().cpu()
        if tuple(sample.shape[1:]) != tuple(checkpoint["sample_shape"]):
            raise ValueError(f"{model_name} generated an unexpected sample shape: {tuple(sample.shape)}")
        normalization = checkpoint.get("normalization")
        if normalization is not None:
            sample = sample * normalization["std"] + normalization["mean"]
        if not torch.isfinite(sample).all():
            raise ValueError(f"{model_name} generated nonfinite values")
        batches.append(sample)
        if start + n == count or (start + n) % max(batch_size, 250_000) < batch_size:
            LOGGER.info("sampling | %s | %s/%s", model_name, f"{start + n:,}", f"{count:,}")
    samples = torch.cat(batches)
    endpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = endpoint_path.with_suffix(".partial.pt")
    torch.save(samples, temporary)
    temporary.replace(endpoint_path)
    _write_json(metadata_path, identity)
    del model, checkpoint, samples, batches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.load(endpoint_path, map_location="cpu", weights_only=True, mmap=True)


def _test_test_metrics(reference: torch.Tensor, probabilities: torch.Tensor, feature_block: int,
                       absolute: bool, gamma: float, mmd_subset: int, device: str) -> dict:
    half = len(reference) // 2
    if half < 2:
        raise ValueError("Test-test requires at least four reference samples")
    first, second = reference[:half].to(device), reference[half:2 * half].to(device)
    coordinate_cache = tail_coverage_reference(first, probabilities, feature_block=feature_block,
                                               absolute=absolute)
    event_cache = tail_coverage_reference(maximum_event(first, absolute=absolute), probabilities)
    coordinate = tail_coverage_curve(second, coordinate_cache, mode="log")
    event = tail_coverage_curve(maximum_event(second, absolute=absolute), event_cache, mode="log")
    subset = min(mmd_subset, half)
    return {"coordinate_tce": coordinate.cpu(), "maximum_event_tce": event.cpu(),
            "mmd2": mmd_rbf(first[:subset], second[:subset], gamma=gamma)}


def _score(config, reference: torch.Tensor, samples: dict[str, torch.Tensor], device: str) -> dict:
    settings = config["evaluation"]
    probabilities = torch.logspace(
        torch.log10(torch.tensor(settings["tail_probability_max"])),
        torch.log10(torch.tensor(settings["tail_probability_min"])),
        int(settings["tail_points"]), dtype=torch.float64)
    absolute = config["dataset"]["kind"] == "synthetic"
    reference_device = reference.to(device)
    coordinate_cache = tail_coverage_reference(reference_device, probabilities, feature_block=int(settings["feature_block"]),
                                               absolute=absolute)
    event_cache = tail_coverage_reference(maximum_event(reference_device, absolute=absolute), probabilities)
    subset = min(int(settings["mmd_subset"]), len(reference))
    gamma = mmd_reference_gamma(reference_device[:subset])
    results = {"probabilities": probabilities, "mmd_gamma": gamma, "methods": {}}

    for name, generated in samples.items():
        generated_device = generated.to(device)
        results["methods"][name] = {
            "coordinate_tce": tail_coverage_curve(generated_device, coordinate_cache, mode="log").cpu(),
            "maximum_event_tce": tail_coverage_curve(
                maximum_event(generated_device, absolute=absolute), event_cache, mode="log").cpu(),
            "mmd2": mmd_rbf(reference_device[:subset], generated_device[:subset], gamma=gamma),
        }
        coordinate_area = float(tail_coverage_area(
            results["methods"][name]["coordinate_tce"], probabilities))
        event_area = float(tail_coverage_area(
            results["methods"][name]["maximum_event_tce"], probabilities))
        LOGGER.info("scored | %s | coordinate TCE area=%.4g | max-event TCE area=%.4g | MMD²=%.5g",
                    LABELS[name], coordinate_area, event_area, results["methods"][name]["mmd2"])
        del generated_device
    results["methods"]["test_test"] = _test_test_metrics(
        reference, probabilities, int(settings["feature_block"]), absolute, gamma, subset, device)
    return results


class _CifarLabelProbe(torch.nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        from torchvision.models import resnet18

        network = resnet18(weights=None, num_classes=num_classes)
        network.conv1 = torch.nn.Conv2d(3, 64, 3, padding=1, bias=False)
        network.maxpool = torch.nn.Identity()
        self.features = torch.nn.Sequential(*list(network.children())[:-1])
        self.classifier = network.fc

    def forward(self, images, return_features=False):
        features = self.features(images).flatten(1)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


def _nearest_class_similarity(features, labels, bank_features, bank_labels):
    similarity = torch.full((len(labels),), float("-inf"))
    for label in labels.unique():
        selected = labels == label
        bank = bank_features[bank_labels == label]
        if len(bank):
            similarity[selected] = (features[selected] @ bank.T).max(dim=1).values
    return similarity


def _cifar_probe(config, payload, device):
    probe_path = benchmark_root(config) / "evaluation" / "label_probe_balanced_resnet18.pt"
    probe = _CifarLabelProbe(100).to(device)
    mean = torch.tensor((0.5071, 0.4867, 0.4408), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2675, 0.2565, 0.2761), device=device).view(1, 3, 1, 1)

    def preprocess(images, source):
        images = images.to(device).float()
        if source == "raw":
            images = images / 255
        elif source == "generated":
            images = (images + 1) / 2
        return (images.clamp(0, 1) - mean) / std

    if probe_path.is_file():
        cached = torch.load(probe_path, map_location="cpu", weights_only=True)
        probe.load_state_dict(cached["state"])
        LOGGER.info("CIFAR evaluator | reused balanced ResNet-18 | best epoch=%d", cached["best_epoch"])
    else:
        if "classifier_train" not in payload:
            raise ValueError("Rebuild the CIFAR dataset to include a disjoint, balanced classifier pool")
        images = payload["classifier_train"]
        labels = payload["classifier_train_labels"]
        validation_images = payload["classifier_calibration"][::2]
        validation_labels = payload["classifier_calibration_labels"][::2]
        optimizer = torch.optim.SGD(probe.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        epochs = int(config["evaluation"]["classifier_epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        order = torch.Generator().manual_seed(int(config["run"]["seed"]))
        batch_size = int(config["evaluation"]["classifier_batch_size"])
        best_loss, best_epoch, stale = float("inf"), 0, 0
        for epoch in range(epochs):
            probe.train()
            indices = torch.randperm(len(images), generator=order)
            for start in range(0, len(indices), int(config["evaluation"]["classifier_batch_size"])):
                batch_ids = indices[start:start + batch_size]
                batch = images[batch_ids].to(device).float() / 255
                batch = torch.nn.functional.pad(batch, (4, 4, 4, 4), mode="reflect")
                top, left = torch.randint(0, 9, (2,), device=device).tolist()
                batch = batch[:, :, top:top + 32, left:left + 32]
                flipped = torch.rand(len(batch), device=device) < 0.5
                batch[flipped] = batch[flipped].flip(-1)
                batch = (batch - mean) / std
                loss = torch.nn.functional.cross_entropy(probe(batch), labels[batch_ids].to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()
            probe.eval()
            validation_loss = 0.0
            with torch.inference_mode():
                for start in range(0, len(validation_images), batch_size):
                    batch = preprocess(validation_images[start:start + batch_size], "raw")
                    target = validation_labels[start:start + batch_size].to(device)
                    validation_loss += float(torch.nn.functional.cross_entropy(
                        probe(batch), target, reduction="sum"))
            validation_loss /= len(validation_images)
            if validation_loss < best_loss - 1e-4:
                best_loss, best_epoch, stale = validation_loss, epoch + 1, 0
                best_state = {name: value.detach().cpu().clone() for name, value in probe.state_dict().items()}
            else:
                stale += 1
            if (epoch + 1) % 10 == 0 or epoch == 0 or stale >= 12:
                LOGGER.info("CIFAR evaluator | epoch %d/%d | validation loss=%.4f | best=%d",
                            epoch + 1, epochs, validation_loss, best_epoch)
            if stale >= 12:
                break
        probe.load_state_dict(best_state)
        probe_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": best_state, "best_epoch": best_epoch, "validation_loss": best_loss}, probe_path)
        LOGGER.info("CIFAR evaluator | restored best epoch=%d | validation loss=%.4f", best_epoch, best_loss)

    return probe.eval(), preprocess


class _ImageNetLabelProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights

        network = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.features = torch.nn.Sequential(*list(network.children())[:-1])
        self.classifier = network.fc

    def forward(self, images, return_features=False):
        features = self.features(images).flatten(1)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


def _imagenet_class_ids(wnids):
    if len(wnids) != 1000 or len(set(wnids)) != 1000:
        raise ValueError("ImageNet evaluator needs 1,000 distinct synsets in LT label order")
    # Torchvision's ImageNet outputs follow lexicographically sorted synset folders.
    return torch.tensor(sorted(range(1000), key=wnids.__getitem__), dtype=torch.long)


def _imagenet_probe(device):
    from torchvision.models import ResNet50_Weights

    transform = ResNet50_Weights.IMAGENET1K_V2.transforms()

    def preprocess(images, source):
        is_uint8 = images.dtype == torch.uint8
        images = images.to(device).float()
        if is_uint8:
            images = images / 255
        elif source == "generated":
            images = (images + 1) / 2
        return transform(images.clamp(0, 1))

    return _ImageNetLabelProbe().to(device).eval(), preprocess


def _image_labels(config, samples, device: str, reference_count: int | None = None) -> dict:
    payload = torch.load(_dataset_path(config), map_location="cpu", weights_only=True, mmap=True)
    test_images = payload["test"][:reference_count]
    test_labels = payload["test_labels"][:reference_count]
    set_seed(int(config["run"]["seed"]) + 700_000)
    imagenet = config["dataset"].get("name") == "imagenet_lt"
    if imagenet:
        class_ids = _imagenet_class_ids(payload["class_wnids"])
        probe, preprocess = _imagenet_probe(device)
        bank_images, bank_labels = payload["val"], payload["val_labels"]
        calibration_images, calibration_labels = payload["classifier_calibration"], payload["classifier_calibration_labels"]
        validation_images, validation_labels = payload["classifier_validation"], payload["classifier_validation_labels"]
    else:
        class_ids = torch.arange(100)
        probe, preprocess = _cifar_probe(config, payload, device)
        bank_images, bank_labels = payload["classifier_train"], payload["classifier_train_labels"]
        calibration_images, calibration_labels = payload["classifier_calibration"][1::2], payload["classifier_calibration_labels"][1::2]
        validation_images, validation_labels = payload["classifier_calibration"][::2], payload["classifier_calibration_labels"][::2]
    num_classes = len(class_ids)

    def classify(images, source="reference"):
        predicted, confidence, features = [], [], []
        batch_size = int(config["evaluation"]["classifier_batch_size"])
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = preprocess(images[start:start + batch_size], source)
                logits, embedding = probe(batch, return_features=True)
                probability, index = logits.softmax(dim=1).max(dim=1)
                predicted.append(class_ids[index.cpu()])
                confidence.append(probability.cpu())
                features.append(torch.nn.functional.normalize(embedding.float(), dim=1).cpu())
        return torch.cat(predicted), torch.cat(confidence), torch.cat(features)

    train_counts = torch.bincount(payload["train_labels"], minlength=num_classes)
    n_rare = int(config["evaluation"].get("n_rare_classes", 20))
    if not 0 < n_rare < num_classes:
        raise ValueError("n_rare_classes must be between 1 and the number of classes minus one")
    rare_classes = sorted(class_ids.tolist(), key=lambda cls: (int(train_counts[cls]), cls))[:n_rare]
    rare_classes = torch.tensor(rare_classes, dtype=torch.long)
    rare_train = torch.isin(bank_labels, rare_classes)
    bank_features = classify(bank_images[rare_train], source="raw")[2]
    bank_labels = bank_labels[rare_train]
    val_predictions, val_confidence, val_features = classify(calibration_images, source="raw")
    correct_confidence = val_confidence[val_predictions == calibration_labels]
    if not len(correct_confidence):
        raise ValueError("Image label probe cannot recognize any calibration images")
    confidence_cutoff = float(torch.quantile(correct_confidence, 0.25))

    rare_val = torch.isin(calibration_labels, rare_classes)
    val_similarity = _nearest_class_similarity(val_features[rare_val], calibration_labels[rare_val],
                                               bank_features, bank_labels)
    support_cutoff = torch.full((num_classes,), float("inf"))
    for label in rare_classes:
        matching = calibration_labels[rare_val] == label
        if matching.any():
            support_cutoff[label] = torch.quantile(val_similarity[matching], 0.05)

    def accepted_rare(predicted, confidence, features):
        rare = torch.isin(predicted, rare_classes)
        accepted = torch.zeros(len(predicted), dtype=torch.bool)
        similarity = _nearest_class_similarity(features[rare], predicted[rare], bank_features, bank_labels)
        accepted[rare] = (confidence[rare] >= confidence_cutoff) & (similarity >= support_cutoff[predicted[rare]])
        return accepted

    def rare_precision(predicted, truth, accepted):
        if not accepted.any():
            return 0.0
        weights = class_prior_weights(truth, train_counts) if imagenet else train_counts[truth].float()
        return float(weights[accepted & (predicted == truth)].sum() / weights[accepted].sum())

    initial_cutoff = confidence_cutoff
    for cutoff in torch.linspace(initial_cutoff, 1.0, 41):
        confidence_cutoff = float(cutoff)
        accepted = accepted_rare(val_predictions, val_confidence, val_features)
        if int(accepted.sum()) >= 20 and rare_precision(val_predictions, calibration_labels, accepted) >= 0.9:
            break
    else:
        confidence_cutoff = initial_cutoff

    validation_predicted, validation_confidence, validation_features = classify(validation_images, source="raw")
    validation_accepted = accepted_rare(validation_predicted, validation_confidence, validation_features)
    validation_precision = rare_precision(validation_predicted, validation_labels, validation_accepted)
    reference_predictions, reference_confidence, reference_features = classify(test_images)
    rare_mask = torch.isin(test_labels, rare_classes)
    reference_accepted = accepted_rare(reference_predictions, reference_confidence, reference_features)
    prior = config["evaluation"].get("reference_prior", "empirical")
    if prior not in {"empirical", "train"}:
        raise ValueError(f"Unknown reference class prior: {prior}")
    weights = class_prior_weights(test_labels, train_counts) if prior == "train" else torch.ones(len(test_labels), dtype=torch.float64)
    result = {
        "reference": torch.bincount(reference_predictions, weights=weights, minlength=num_classes),
        "reference_true": torch.bincount(test_labels, weights=weights, minlength=num_classes),
        "reference_prior": prior,
        "n_reference": len(test_labels),
        "rare_classes": rare_classes,
        "probe_correct": int((reference_predictions == test_labels).sum()),
        "probe_rare_correct": int((reference_predictions[rare_mask] == test_labels[rare_mask]).sum()),
        "probe_rare_total": int(rare_mask.sum()),
        "confidence_cutoff": confidence_cutoff,
        "calibration_precision": validation_precision,
        "reference_accepted_count": int(reference_accepted.sum()),
        "accepted_rare": {"reference": torch.bincount(reference_predictions[reference_accepted], weights=weights[reference_accepted], minlength=num_classes)},
    }
    for name, images in samples:
        predicted, confidence, features = classify(images, source="generated")
        result[name] = torch.bincount(predicted, minlength=num_classes)
        accepted = accepted_rare(predicted, confidence, features)
        result["accepted_rare"][name] = torch.bincount(predicted[accepted], minlength=num_classes)
        LOGGER.info("image evaluator | %s | raw rare=%d | accepted rare=%d", LABELS[name],
                    int(result[name][rare_classes].sum()), int(result["accepted_rare"][name].sum()))
        del images
    return result


def _image_summary(counts: dict) -> dict:
    reference = counts["reference"].double() / counts["reference"].sum()
    rare = counts["rare_classes"].long()
    reference_total = float(counts["reference"].sum())
    accepted_mass = float(counts["accepted_rare"]["reference"][rare].sum())
    accepted_reference = counts.get("reference_accepted_count", int(accepted_mass))
    rare_mass = accepted_mass / reference_total
    probe_rare_accuracy = counts["probe_rare_correct"] / counts["probe_rare_total"] if counts["probe_rare_total"] else 0.0
    reliable = probe_rare_accuracy >= 0.6 and accepted_reference >= 30 and counts["calibration_precision"] >= 0.9
    summary = {
        "reference_prior": counts.get("reference_prior", "empirical"),
        "reference_rare_mass_pct": 100 * rare_mass,
        "true_rare_mass_pct": 100 * float(counts["reference_true"][rare].sum() / counts["reference_true"].sum()),
        "probe_accuracy_pct": 100 * counts["probe_correct"] / counts.get("n_reference", reference_total),
        "probe_rare_accuracy_pct": 100 * probe_rare_accuracy,
        "calibration_precision_pct": 100 * counts["calibration_precision"],
        "accepted_reference_rare": accepted_reference,
        "rare_recovery_valid": bool(reliable),
        "methods": {},
    }
    for name in METHODS:
        generated = counts[name].double() / counts[name].sum()
        generated_rare_mass = float(counts["accepted_rare"][name][rare].sum()) / float(counts[name].sum())
        summary["methods"][name] = {
            "rare_recovery_pct": 100 * generated_rare_mass / rare_mass if rare_mass > 0 else float("nan"),
            "label_tv_pct": 50 * float((generated - reference).abs().sum()),
        }
    return summary


def check_evaluation(config_path: str | Path) -> None:
    """Verify every source checkpoint and the vendor backend before expensive work."""
    config = load_config(config_path)
    for name in TRAINED_METHODS:
        path = benchmark_root(config) / "models" / name / "checkpoint.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Train {name} first: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if checkpoint["config"]["network"] != config["network"]:
            raise ValueError(f"Checkpoint uses an outdated network; rerun pilot and training: {path}")
        if name == "tedm_origin":
            check_tedm(checkpoint["model_params"].get("package_root"))
    LOGGER.info("evaluation preflight passed | %s", config["run"]["name"])


def evaluate(config_path: str | Path) -> Path:
    check_evaluation(config_path)
    config = load_config(config_path)
    root = benchmark_root(config) / "evaluation"
    endpoint_dir = root / "endpoints"
    result_path = root / "metrics.pt"
    image_dataset = config["dataset"]["kind"] == "image"
    device = config["evaluation"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Evaluation requests CUDA, but no GPU is available")
    seeds = {name: int(config["run"]["seed"]) + index + 1 for index, name in enumerate(TRAINED_METHODS)}
    seeds["ddim_v"] = seeds["ddpm_v"]
    if image_dataset:
        payload = torch.load(_dataset_path(config), map_location="cpu", weights_only=True, mmap=True)
        n_reference = len(payload["test"])
        count = int(config["evaluation"]["n_samples"])
        if config["dataset"]["name"] == "cifar100_lt":
            count = min(count, n_reference)
            n_reference = count
        del payload
        samples = ((name, _draw_model(config, name, count, seeds[name.removesuffix("_zero")],
                                      int(config["evaluation"]["batch_size"]), device, endpoint_dir / f"{name}.pt"))
                   for name in METHODS)
        label_counts = _image_labels(config, samples, device, reference_count=n_reference)
        label_metrics = _image_summary(label_counts)
        LOGGER.info("image label probe | accuracy=%.1f%% | rare-class accuracy=%.1f%%",
                    label_metrics["probe_accuracy_pct"], label_metrics["probe_rare_accuracy_pct"])
        LOGGER.info("image quality gate | confidence>=%.3f | calibration precision=%.1f%% | accepted real rare=%d/%d | report recovery=%s",
                    label_counts["confidence_cutoff"], label_metrics["calibration_precision_pct"],
                    label_metrics["accepted_reference_rare"], n_reference, label_metrics["rare_recovery_valid"])
        result = {"label_counts": label_counts, "label_metrics": label_metrics,
                  "n_reference": n_reference, "n_generated": count}
    else:
        n_samples = config["evaluation"].get("n_samples")
        if n_samples is None:
            reference = torch.load(_dataset_path(config), map_location="cpu", weights_only=True)["test"].float()
            count = len(reference)
        else:
            count = int(n_samples)
            reference_path = endpoint_dir / "reference.pt"
            reference = None
            if reference_path.is_file():
                cached = torch.load(reference_path, map_location="cpu", weights_only=True)
                if isinstance(cached, torch.Tensor) and len(cached) == count and torch.isfinite(cached).all():
                    reference = cached
            if reference is None:
                reference = _reference(config, count, int(config["run"]["seed"]) + 90_000)
            reference_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(reference, reference_path)

        samples = {name: _draw_model(config, name, count, seeds[name.removesuffix("_zero")],
                                     int(config["evaluation"]["batch_size"]), device, endpoint_dir / f"{name}.pt")
                   for name in METHODS}
        result = _score(config, reference, samples, device)
        result.update({"n_reference": len(reference), "n_generated": count,
                       "evaluation": config["evaluation"]})
    root.mkdir(parents=True, exist_ok=True)
    torch.save(result, result_path)
    LOGGER.info("saved evaluation | %s", result_path)
    return result_path


def _figure(config_path: Path) -> list[Path]:
    config = load_config(config_path)
    result_path = benchmark_root(config) / "evaluation" / "metrics.pt"
    result = torch.load(result_path, map_location="cpu", weights_only=True)
    from .plotting import plot_dataset
    return plot_dataset(config, result)


def figures(config_paths: list[Path]) -> list[Path]:
    root = Path(__file__).resolve().parents[1]
    figure_dir = root / "figures"
    table_dir = root / "tables"
    figure_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    paths = []
    for config_path in config_paths:
        sources = _figure(config_path)
        for source in sources:
            destination = table_dir if source.suffix == ".tex" else figure_dir
            target = destination / source.name
            shutil.copy2(source, target)
            paths.append(target)
        if any(source.suffix == ".tex" for source in sources):
            name = load_config(config_path)["run"]["name"]
            for obsolete in (f"{name}__label_recovery__table.pdf", f"{name}__class_frequency__plot.pdf",
                             f"{name}__label_recovery__table.tex"):
                (figure_dir / obsolete).unlink(missing_ok=True)
    LOGGER.info("figures and tables ready | %s, %s", figure_dir, table_dir)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "evaluate", "figure"))
    parser.add_argument("configs", nargs="+", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    if args.stage == "check":
        for config_path in args.configs:
            check_evaluation(config_path)
    elif args.stage == "evaluate":
        for config_path in args.configs:
            evaluate(config_path)
    else:
        figures(args.configs)
