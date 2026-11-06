"""Dtype and random-seed helpers used by the benchmark runners."""

import random

import numpy as np
import torch


def parse_dtype(name: str) -> torch.dtype:
    dtypes = {"float32": torch.float32, "float": torch.float32, "float64": torch.float64,
              "double": torch.float64, "bfloat16": torch.bfloat16, "float16": torch.float16, "half": torch.float16}
    key = str(name).lower()
    if key not in dtypes:
        raise ValueError(f"Unsupported dtype: {name!r}")
    return dtypes[key]


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
