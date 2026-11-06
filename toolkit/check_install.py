"""Check installed dependency APIs and annotation resources before running tests."""

import importlib
from importlib.resources import files
import logging


LOGGER = logging.getLogger(__name__)
REQUIRED_APIS = {
    "gendynamics.datasets": ("fetch_synthetic_data",),
    "gendynamics._noise": ("sample_scaled_isotropic_alpha_stable", "sample_unbalanced_highdim_alpha_stable_mixture"),
    "gendynamics.diffusion": ("DDPMV", "DLPMEps"),
    "gendynamics.thirdparty": ("TEDMOrigin", "DLPMEpsOrigin", "_import_tedm_vendor"),
    "jeanzaydata": ("fetch_real_data",),
    "jeanzaydata._dataset": ("read_rgb_resized",),
    "jeanzaydata._cifar100_lt": ("load_cifar100_lt_arrays",),
    "jeanzaydata._imagenet_lt": ("_parse_imagenet_lt_split_file", "_resolve_imagenet_lt_annotation", "_resolve_imagenet_lt_image_path", "_resolve_imagenet_root"),
}


def check() -> None:
    for name in ("gendynamics", "jeanzaydata"):
        package = importlib.import_module(name)
        LOGGER.info("%s imported from %s", name, getattr(package, "__file__", None))
    for name, attributes in REQUIRED_APIS.items():
        try:
            module = importlib.import_module(name)
        except ImportError as error:
            raise RuntimeError(f"Cannot import required dependency {name}: {error}. See the package paths above; rerun make install.") from error
        missing = [attr for attr in attributes if not callable(getattr(module, attr, None))]
        if missing:
            raise RuntimeError(f"Incompatible {name}: missing {missing}; loaded from {module.__file__}")
    root = files("jeanzaydata").joinpath("resources/imagenet_lt/annotations")
    for split in ("train", "val", "test"):
        annotation = root.joinpath(f"ImageNet_LT_{split}.txt")
        if not annotation.is_file():
            raise FileNotFoundError(f"Installed jeanzaydata is missing annotation resource: {annotation}")
    for name in ("toolkit.training", "toolkit.evaluation", "toolkit.learning_curves"):
        importlib.import_module(name)
    LOGGER.info("All required installed APIs and ImageNet annotation resources are available")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    check()
