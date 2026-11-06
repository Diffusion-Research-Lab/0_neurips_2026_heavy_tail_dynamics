import os
from pathlib import Path

from hrrr_cities import EAST_CITIES
from hrrr_hourly_common import build_dataset


ASSET_DIR = Path(os.environ.get("ASSET_DIR", Path(__file__).resolve().parents[1] / ".assets"))
OUTPUT = ASSET_DIR / "datasets/hrrr_east_hourly_precip_150d_nonzero.pt"


if __name__ == "__main__":
    build_dataset("east", EAST_CITIES, OUTPUT)
