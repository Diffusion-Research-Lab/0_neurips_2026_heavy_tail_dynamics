"""Check installed dependency APIs before running tests."""

import importlib
import logging


LOGGER = logging.getLogger(__name__)
REQUIRED_APIS = {
    "gendynamics.datasets": ("fetch_synthetic_data",),
    "gendynamics._noise": ("sample_scaled_isotropic_alpha_stable", "sample_unbalanced_highdim_alpha_stable_mixture"),
    "gendynamics.diffusion": ("DDPMV", "DLPMEps"),
    "gendynamics.thirdparty": ("TEDMOrigin", "DLPMEpsOrigin", "_import_tedm_vendor"),
    "jeanzaydata": ("fetch_real_data",),
    "jeanzaydata._cifar100_lt": ("load_cifar100_lt_arrays",),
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
    for name in ("toolkit.training", "toolkit.evaluation", "toolkit.learning_curves"):
        importlib.import_module(name)
    LOGGER.info("All required installed APIs are available")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    check()
