import logging
import time
from pathlib import Path

import dynamical_catalog
import numpy as np
import torch
from joblib import Parallel, delayed
from pyproj import CRS, Transformer


START = np.datetime64("2014-10-06T00")
END = np.datetime64("2026-09-30T23")
N_TRAIN = 20_000
N_VAL = 1_000
SEED = 0
DOWNLOAD_JOBS = 4
N_CITIES = 150
logger = logging.getLogger(__name__)


def split_nonzero_hours(values, hours):
    """Keep every complete nonzero hour, then reserve fixed training and validation sets."""
    if values.shape != (len(hours), N_CITIES):
        raise ValueError(f"Expected hourly precipitation shaped ({len(hours)}, {N_CITIES})")
    finite = np.isfinite(values)
    if (values[finite] < 0).any():
        raise ValueError("Hourly precipitation must be nonnegative")
    complete = finite.all(axis=1)
    zero = complete & (values == 0).all(axis=1)
    eligible = np.flatnonzero(complete & ~zero)
    if len(eligible) <= N_TRAIN + N_VAL:
        raise RuntimeError(f"Only {len(eligible):,} complete nonzero hours; need more than {N_TRAIN + N_VAL:,} for a nonempty test set")
    selected = np.random.default_rng(SEED).permutation(eligible)
    indices = {"train": selected[:N_TRAIN], "val": selected[N_TRAIN:N_TRAIN + N_VAL],
               "test": selected[N_TRAIN + N_VAL:]}
    times_ns = hours.astype("datetime64[ns]").astype(np.int64)
    if len(np.unique(times_ns)) != len(times_ns):
        raise ValueError("Hourly timestamps must be distinct")
    return {
        **{split: torch.from_numpy(values[rows].copy()) for split, rows in indices.items()},
        "hour_time_ns": {split: torch.from_numpy(times_ns[rows].copy()) for split, rows in indices.items()},
        "complete_hours": int(complete.sum()),
        "zero_hours": int(zero.sum()),
        "nonzero_hours": len(eligible),
        "conditioning": "at_least_one_city_positive",
        "split_seed": SEED,
    }


def load_city(city_id, name, ix, iy, rain, hours, n_cities):
    started = time.perf_counter()
    hourly = (rain.isel(y=iy, x=ix).sel(time=slice(hours[0], hours[-1])) * 3600.0).load().reindex(time=hours)
    values = hourly.values.astype(np.float32)
    finite = np.isfinite(values)
    if (values[finite] < 0).any():
        raise ValueError(f"{name}: negative hourly precipitation")
    logger.info("HRRR | city=%03d/%03d %s | valid hours=%s/%s | elapsed=%.1fs",
                city_id + 1, n_cities, name, f"{finite.sum():,}", f"{len(hours):,}",
                time.perf_counter() - started)
    return values


def build_dataset(region, cities, output: Path):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    started = time.perf_counter()
    if output.is_file():
        try:
            cached = torch.load(output, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError):
            cached = {}
        valid = isinstance(cached, dict) and cached.get("region") == region
        valid = valid and cached.get("conditioning") == "at_least_one_city_positive" and cached.get("split_seed") == SEED
        sizes = {"train": N_TRAIN, "val": N_VAL,
                 "test": cached.get("nonzero_hours", 0) - N_TRAIN - N_VAL} if valid else {}
        if valid and sizes["test"] > 0 and all(
                isinstance(cached.get(split), torch.Tensor) and cached[split].shape == (size, N_CITIES)
                for split, size in sizes.items()):
            logger.info("HRRR-%s | reuse existing dataset=%s", region, output)
            return
        logger.info("HRRR-%s | stale preprocessing or split sizes; rebuilding %s", region, output)
    if len(cities) != N_CITIES or len({name for name, _, _ in cities}) != N_CITIES:
        raise ValueError(f"HRRR-{region}: exactly {N_CITIES} distinct named cities are required")
    logger.info("HRRR-%s | cities=%d | hourly precipitation | workers=%d", region, N_CITIES, DOWNLOAD_JOBS)

    ds = dynamical_catalog.open("noaa-hrrr-analysis", chunks=None)
    rain = ds["precipitation_surface"]
    if "spatial_ref" in ds:
        crs = CRS.from_cf(ds["spatial_ref"].attrs)
    else:
        crs = CRS.from_proj4(
            "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
            "+a=6371229 +b=6371229 +units=m +no_defs"
        )
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    grid_x, grid_y = ds.x.values, ds.y.values
    grid_cells = []
    for name, lat, lon in cities:
        x, y = transformer.transform(lon, lat)
        ix = int(np.abs(grid_x - x).argmin())
        iy = int(np.abs(grid_y - y).argmin())
        if not np.isfinite([x, y]).all() or ix >= len(grid_x) or iy >= len(grid_y):
            raise ValueError(f"HRRR-{region}: invalid grid location for {name}")
        if abs(grid_x[ix] - x) > 5_000 or abs(grid_y[iy] - y) > 5_000:
            raise ValueError(f"HRRR-{region}: {name} falls outside the HRRR grid")
        grid_cells.append((ix, iy))
    if len(set(grid_cells)) != N_CITIES:
        raise ValueError(f"HRRR-{region}: two cities map to the same HRRR grid cell")

    hours = np.arange(START, END + np.timedelta64(1, "h"), np.timedelta64(1, "h"))
    results = Parallel(n_jobs=DOWNLOAD_JOBS, prefer="threads")(
        delayed(load_city)(i, name, ix, iy, rain, hours, len(cities))
        for i, ((name, _, _), (ix, iy)) in enumerate(zip(cities, grid_cells, strict=True))
    )
    values = np.stack(results, axis=1)
    payload = split_nonzero_hours(values, hours)
    logger.info("HRRR-%s | complete aligned hours=%s/%s | removed zero vectors=%s | retained=%s | per-city valid min/median/max=%s/%s/%s",
                region, f"{payload['complete_hours']:,}", f"{len(hours):,}", f"{payload['zero_hours']:,}", f"{payload['nonzero_hours']:,}",
                *(f"{int(x):,}" for x in np.percentile(np.isfinite(values).sum(axis=0), [0, 50, 100])))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.pt")
    torch.save({
        **payload,
        "cities": [name for name, _, _ in cities],
        "city_lat_lon": torch.tensor([(lat, lon) for _, lat, lon in cities], dtype=torch.float64),
        "city_grid_xy": torch.tensor(grid_cells, dtype=torch.int64),
        "units": "mm / hour",
        "region": region,
        "source": "noaa-hrrr-analysis",
        "city_source": "2025 U.S. Census Places Gazetteer",
    }, temporary)
    temporary.replace(output)
    logger.info("HRRR-%s | saved=%s | train/val/test=%s/%s/%s | dim=%d | elapsed=%.1f min",
                region, output, f"{N_TRAIN:,}", f"{N_VAL:,}", f"{len(payload['test']):,}",
                N_CITIES,
                (time.perf_counter() - started) / 60)
