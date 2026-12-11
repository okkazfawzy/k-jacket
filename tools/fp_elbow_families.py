"""False-positive test: how often does the elbow detector ACCEPT non-elbow
families from the real Pipework dataset, under the baseline vs. relaxed gates?

Fits a fingerprint per file (same as sweep_elbow_gates) for a sample of every
non-elbow family and reports the accept rate.

Usage::

    python -m tools.fp_elbow_families --n 8 --seed 7
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from kjacket.step2_cleanup import cleanup_cloud
from kjacket.config import Phase1Config
from kjacket.validation_pipework import load_xyz, normalize_units, voxel_downsample, limit_points
import kjacket.step3b_elbow as E
from tools.sweep_elbow_gates import _fingerprint, first_fail

DATA_ROOT = Path("data/datasets/pipework_full")
CACHE = Path("artifacts")

FAMILIES = [
    "Pipe", "Flange", "Flange WN", "BlindFlange", "OrificeFlange",
    "Valve", "Safety Valve", "Tee", "Tee RED", "Cross", "Olet",
    "Reducer CONC", "Reducer ECC", "Reducer Insert", "Strainer",
]

GATE_SETS = {
    "baseline": (E._TORUS_REL_MAX, E._RATIO_EDGE, E._RATIO_UPPER, E._PLANAR_TOL,
                 E._SPAN_MIN_DEG, E._CONF_MIN),
    "relaxed": (0.30, 1.10, E._RATIO_UPPER, 1.60, 8.0, 0.37),
}


def fit_family(fam: str, n: int, rng) -> list[dict]:
    root = DATA_ROOT / fam
    files = sorted(root.glob("*.xyz"))
    if not files:
        return []
    sel = rng.choice(len(files), size=min(n, len(files)), replace=False)
    cfg = Phase1Config()
    out = []
    for i in sel:
        f = files[i]
        try:
            pts = normalize_units(load_xyz(f))
            pts = voxel_downsample(pts, 2.0)
            pts = limit_points(pts, 250_000)
            clean, _ = cleanup_cloud(pts, cfg)
            fp = _fingerprint(clean)
        except Exception:  # noqa: BLE001 - resilient per-file
            fp = None
        if fp is not None:
            np.savez_compressed(
                str(CACHE / ("NEG_" + fam.replace(" ", "_") + "_" + f.stem + ".npz")), **fp)
        out.append(fp)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="samples per family")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cache", action="store_true", help="reuse NEG_*.npz if present")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    results: dict[str, list[dict]] = {}
    for fam in FAMILIES:
        cached = sorted(CACHE.glob("NEG_" + fam.replace(" ", "_") + "_*.npz"))
        if args.cache and cached:
            fps = []
            for npz in cached:
                with np.load(npz) as d:
                    fps.append({k: float(d[k]) for k in d.files})
        else:
            t0 = time.perf_counter()
            fps = [fp for fp in fit_family(fam, args.n, rng) if fp is not None]
            print(f"  {fam:<16} fitted {len(fps)} in {time.perf_counter() - t0:.0f}s", flush=True)
        results[fam] = fps

    print(f"\n{'family':<16} {'n':>3} " + " ".join(f"{g:>9}" for g in GATE_SETS))
    totals = {g: [0, 0] for g in GATE_SETS}
    for fam, fps in results.items():
        if not fps:
            continue
        rates = []
        for g in GATE_SETS:
            acc = sum(first_fail(fp, *GATE_SETS[g]) is None for fp in fps)
            totals[g][0] += acc
            totals[g][1] += len(fps)
            rates.append(f"{acc}/{len(fps)}")
        print(f"{fam:<16} {len(fps):>3} " + " ".join(f"{r:>9}" for r in rates))

    print(f"\n{'FALSE POSITIVES':<16} {'':>3} " +
          " ".join(f"{totals[g][0]}/{totals[g][1]:<7}" for g in GATE_SETS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
