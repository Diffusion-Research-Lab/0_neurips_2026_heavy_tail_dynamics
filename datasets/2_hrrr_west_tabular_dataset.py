import os
from pathlib import Path

from hrrr_cities import WEST_CITIES
from hrrr_hourly_common import build_dataset


ASSET_DIR = Path(os.environ.get("ASSET_DIR", Path(__file__).resolve().parents[1] / ".assets"))
OUTPUT = ASSET_DIR / "datasets/hrrr_west_hourly_precip_150d_nonzero.pt"


if __name__ == "__main__":
    build_dataset("west", WEST_CITIES, OUTPUT)
