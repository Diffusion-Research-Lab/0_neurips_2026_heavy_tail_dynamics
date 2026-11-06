"""Report exact zero vectors and the lower tail of raw 150-city precipitation norms."""

import argparse
import os
from pathlib import Path

import torch


def inspect_dataset(path: Path) -> None:
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    print(f"\nHRRR-{data.get('region', '?').upper()} | {path}")
    print(f"source={data.get('source')} | units={data.get('units')} | conditioning={data.get('conditioning', 'none')}")
    print(f"{'split':<10} {'zero vectors':>14} {'samples':>12} {'percentage':>12}")
    norms, maxima = [], []
    total_zero = total_samples = 0
    for split in ("train", "val", "test"):
        x = data[split]
        if x.ndim != 2 or x.shape[1] != 150 or len(x) == 0:
            raise ValueError(f"{split}: expected nonempty (N, 150), got {tuple(x.shape)}")
        if not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"{split}: expected finite, nonnegative raw precipitation")
        count = int((x == 0).all(dim=1).sum())
        print(f"{split:<10} {count:>14,} {len(x):>12,} {100 * count / len(x):>11.4f}%")
        total_zero += count
        total_samples += len(x)
        # Float64 avoids turning tiny positive float32 vectors into zeros when squaring.
        norms.append(torch.linalg.vector_norm(x.double(), dim=1))
        maxima.append(x.amax(dim=1).double())
    print(f"{'ALL':<10} {total_zero:>14,} {total_samples:>12,} {100 * total_zero / total_samples:>11.4f}%")
    norms, maxima = torch.cat(norms), torch.cat(maxima)
    nonzero = maxima > 0
    norms, maxima = norms[nonzero], maxima[nonzero]
    print(f"Nonzero rows: {len(norms):,}; test size after 20,000 train + 1,000 val: {max(0, len(norms) - 21000):,}")
    if len(norms) == 0:
        return
    print("\nLower quantiles among nonzero rows (raw mm/hour units):")
    print(f"{'quantile':>10} {'L2 norm':>14} {'max city':>14}")
    probabilities = torch.tensor([0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5], dtype=torch.float64)
    for q, radius, maximum in zip(probabilities, torch.quantile(norms, probabilities), torch.quantile(maxima, probabilities)):
        print(f"{100 * float(q):>9.1f}% {float(radius):>14.6g} {float(maximum):>14.6g}")
    print("\nThreshold counts among NONZERO rows only:")
    print(f"{'threshold':>12} {'L2 <= threshold':>18} {'percent':>10} {'max city <= threshold':>24} {'percent':>10}")
    for threshold in (1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0):
        n_radius, n_maximum = int((norms <= threshold).sum()), int((maxima <= threshold).sum())
        print(f"{threshold:>12g} {n_radius:>18,} {100 * n_radius / len(norms):>9.4f}% {n_maximum:>24,} {100 * n_maximum / len(norms):>9.4f}%")


if __name__ == "__main__":
    asset_dir = Path(os.environ.get(
        "ASSET_DIR", Path(os.environ.get("WORK", ".")) / "0_neurips_2026_heavy_tail_dynamics_assets"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=asset_dir / "datasets")
    parser.add_argument("--nonzero", action="store_true", help="Inspect the new filtered datasets instead of the original files")
    args = parser.parse_args()
    torch.set_num_threads(4)
    suffix = "_nonzero" if args.nonzero else ""
    for region in ("east", "west"):
        inspect_dataset(args.root / f"hrrr_{region}_hourly_precip_150d{suffix}.pt")
