"""Install and verify the third-party sources used by the benchmarks."""

import argparse
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile

import gendynamics
from gendynamics.thirdparty import _import_tedm_vendor


DLPM_REVISION = "faecd3a8bcea2f1eb59dfc8dc31b5d8a8d278dd5"
LOGGER = logging.getLogger(__name__)


def tedm_root() -> Path:
    return Path(gendynamics.__file__).resolve().parent / "_vendor/physicsnemo"


def check_tedm(package_root: str | None = None) -> None:
    root = Path(package_root).expanduser() if package_root else tedm_root()
    try:
        _import_tedm_vendor(str(root))
    except (FileNotFoundError, ImportError) as error:
        raise RuntimeError(f"t-EDM backend is unavailable; checkout root={str(root)!r}\n"
                           f"Run make install.\n{error}") from error


def ensure_tedm() -> Path:
    """Validate real vendor imports and replace incomplete source without deleting it."""
    target = tedm_root()
    if target.exists():
        try:
            _import_tedm_vendor(str(target))
            return target
        except (FileNotFoundError, AttributeError):
            LOGGER.warning("Incomplete/incompatible PhysicsNeMo source: %s; fetching v2.0.0", target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staged = Path(temporary) / "physicsnemo"
        subprocess.run(["git", "clone", "--depth", "1", "--branch", "v2.0.0",
                        "https://github.com/NVIDIA/physicsnemo.git", str(staged)], check=True)
        _import_tedm_vendor(str(staged))
        if target.exists():
            backup = Path(tempfile.mkdtemp(prefix="physicsnemo-backup-", dir=target.parent)) / "physicsnemo"
            target.rename(backup)
            LOGGER.warning("Previous PhysicsNeMo checkout preserved at %s", backup)
        shutil.move(str(staged), target)
    check_tedm(str(target))
    return target


def dlpm_root() -> Path:
    return Path(gendynamics.__file__).resolve().parent / "_vendor" / "DLPM"


def ensure_dlpm() -> Path:
    target = dlpm_root()
    required = ("dlpm/configs/2d_data.yml", "dlpm/methods/GenerativeLevyProcess.py", "bem/datasets/Distributions.py")
    if all((target / path).is_file() for path in required):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staged = Path(temporary) / "DLPM"
        subprocess.run(["git", "clone", "https://github.com/hcherkaoui/DLPM", str(staged)], check=True)
        subprocess.run(["git", "-C", str(staged), "checkout", "--detach", DLPM_REVISION], check=True)
        if not all((staged / path).is_file() for path in required):
            raise FileNotFoundError("The downloaded DLPM source is incomplete")
        if target.exists():
            backup = Path(tempfile.mkdtemp(prefix="dlpm-backup-", dir=target.parent)) / "DLPM"
            target.rename(backup)
            LOGGER.warning("Previous DLPM checkout preserved at %s", backup)
        shutil.move(str(staged), target)
    return target


def check_backends() -> None:
    """Exercise loss, backward, and sampling for both third-party adapters on CPU."""
    import torch
    from gendynamics.nn import MLPModel
    from gendynamics.thirdparty import DLPMEpsOrigin, TEDMOrigin

    torch.set_num_threads(1)
    torch.manual_seed(0)
    for name, model_class, params in (
        ("t-EDM", TEDMOrigin,
         {"package_root": str(tedm_root()), "nu": 2.2, "sigma_min": 0.005, "sigma_max": 5.0, "sigma_data": 1.0}),
        ("DLPM author adapter", DLPMEpsOrigin, {"authors_root": str(dlpm_root()), "alpha": 1.8}),
    ):
        net = MLPModel(dim=2, width=16, depth=1, time_dim=8)
        model = model_class(net=net, dim=2, n_steps=4, device="cpu", **params)
        loss = model.loss(torch.randn(8, 2))
        if not torch.isfinite(loss):
            raise RuntimeError(f"{name} produced a nonfinite loss")
        loss.backward()
        samples = model.sample(8)
        if samples.shape != (8, 2) or not torch.isfinite(samples).all():
            raise RuntimeError(f"{name} produced invalid samples")
        LOGGER.info("%s | CPU loss/backward/sampling passed", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", choices=("all", "tedm", "dlpm", "check", "check-tedm"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    if args.vendor == "check-tedm":
        check_tedm()
        print("t-EDM backend imports successfully")
    elif args.vendor == "dlpm":
        print(ensure_dlpm())
    elif args.vendor == "tedm":
        print(ensure_tedm())
    elif args.vendor == "check":
        check_backends()
    else:
        print(ensure_tedm())
        print(ensure_dlpm())
        check_backends()
