import logging
import os
import time
from pathlib import Path
import numpy as np
import requests
import torch
from joblib import Parallel, delayed


URL = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer/0/query"
OUTPUT = Path(os.environ.get("ASSET_DIR", Path(__file__).resolve().parents[1] / ".assets")) / "datasets/us_wildfire_size.pt"
N_TRAIN = 25_000
N_VAL = 1_000
N_TEST = 1_000_000
N_TOTAL = N_TRAIN + N_VAL + N_TEST
YEARS = range(1992, 2025)
BATCH_SIZE = 2_000
DOWNLOAD_JOBS = 4
SEED = 0
logger = logging.getLogger(__name__)


def query(params):
    """Fetch one ArcGIS response, retrying transient failures."""
    with requests.Session() as session:
        for attempt in range(5):
            try:
                response = session.post(URL, data={**params, "f": "json"}, timeout=120)
                response.raise_for_status()
                payload = response.json()
                if "error" in payload:
                    raise RuntimeError(f"ArcGIS error: {payload['error']}")
                return payload
            except requests.RequestException as exc:
                retryable = not isinstance(exc, requests.HTTPError) or response.status_code in {429, 500, 502, 503, 504}
                if attempt == 4 or not retryable:
                    raise
                logger.warning("ArcGIS request failed (%s); retry %d/4", exc, attempt + 1)
                time.sleep(2**attempt)


def fetch_fire_ids(year):
    """Fetch one year's positive-size fire IDs below the ArcGIS ID-array cap."""
    payload = query({"where": f"fire_size > 0 AND fire_year = {year}", "returnIdsOnly": "true"})
    ids = np.asarray(payload.get("objectIds", []), dtype=np.int64)
    if len(ids) >= 1_000_000 or payload.get("exceededTransferLimit"):
        raise RuntimeError(f"ArcGIS truncated the fire IDs for {year}")
    return ids


def fetch_fire_batch(ids):
    """Fetch fire sizes and verify that the API returned the full requested batch."""
    payload = query({"objectIds": ",".join(map(str, ids)), "outFields": "objectid,fire_size",
                     "returnGeometry": "false"})
    features = payload.get("features")
    if not isinstance(features, list) or payload.get("exceededTransferLimit"):
        raise RuntimeError("ArcGIS returned an incomplete fire-size batch")

    returned_ids = np.asarray([row["attributes"]["objectid"] for row in features], dtype=np.int64)
    if len(returned_ids) != len(ids) or not np.array_equal(np.sort(returned_ids), np.sort(ids)):
        raise RuntimeError("ArcGIS returned missing or duplicate fire IDs")

    sizes = np.asarray([row["attributes"]["fire_size"] for row in features], dtype=np.float32)
    if not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError("ArcGIS returned nonfinite or nonpositive fire sizes")
    return sizes


def download_fire_sizes():
    """Draw distinct positive-size wildfires and download their final sizes."""
    started = time.perf_counter()
    yearly_ids = Parallel(n_jobs=DOWNLOAD_JOBS, prefer="threads")(
        delayed(fetch_fire_ids)(year) for year in YEARS
    )
    ids = np.concatenate(yearly_ids)
    if len(ids) < N_TOTAL or np.unique(ids).size != len(ids):
        raise RuntimeError(f"ArcGIS has too few distinct positive-size fires for {N_TOTAL:,} samples")

    rng = np.random.default_rng(SEED)
    selected = rng.choice(ids, size=N_TOTAL, replace=False)
    batches = [selected[start:start + BATCH_SIZE] for start in range(0, N_TOTAL, BATCH_SIZE)]
    logger.info("Fire | available=%s | requested=%s | batches=%d | workers=%d",
                f"{len(ids):,}", f"{N_TOTAL:,}", len(batches), DOWNLOAD_JOBS)

    results = Parallel(n_jobs=DOWNLOAD_JOBS, prefer="threads", return_as="generator")(
        delayed(fetch_fire_batch)(batch) for batch in batches
    )
    chunks = []
    for completed, sizes in enumerate(results, start=1):
        chunks.append(sizes)
        if completed % 25 == 0 or completed == len(batches):
            logger.info("Fire | batches=%d/%d | downloaded=%s | elapsed=%.1f min",
                        completed, len(batches), f"{sum(map(len, chunks)):,}", (time.perf_counter() - started) / 60)

    x = torch.from_numpy(np.concatenate(chunks)).unsqueeze(1)
    return x[torch.from_numpy(rng.permutation(len(x)))]


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    if OUTPUT.is_file():
        try:
            cached = torch.load(OUTPUT, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError):
            cached = {}
        valid = isinstance(cached, dict) and cached.get("columns") == ["fire_size"]
        if valid and all(len(cached.get(split, ())) == count for split, count in
                         (("train", N_TRAIN), ("val", N_VAL), ("test", N_TEST))):
            logger.info("Fire | reuse existing dataset=%s", OUTPUT)
            raise SystemExit(0)
        logger.info("Fire | stale split sizes; rebuilding %s", OUTPUT)

    x = download_fire_sizes()
    train, val, test = x[:N_TRAIN], x[N_TRAIN:N_TRAIN + N_VAL], x[N_TRAIN + N_VAL:]
    payload = {
        "train": train,
        "val": val,
        "test": test,
        "columns": ["fire_size"],
        "source": URL,
        "units": "acres",
        "description": "Final sizes of distinct positive-size U.S. wildfires from FPA-FOD",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".partial.pt")
    torch.save(payload, temporary)
    temporary.replace(OUTPUT)

    logger.info("Fire | saved=%s | train/val/test=%s/%s/%s | size=%.1f MiB", OUTPUT,
                f"{len(train):,}", f"{len(val):,}", f"{len(test):,}", OUTPUT.stat().st_size / 2**20)
    logger.info("Fire | q99.9=%.3g acres | max=%.3g acres", torch.quantile(x[:, 0], 0.999).item(), x.max().item())
