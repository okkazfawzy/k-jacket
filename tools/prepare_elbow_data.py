"""Prepare balanced binary elbow classification dataset for PointNet training.

Creates train/val splits for elbow-vs-not binary classifier from the full
Pipework dataset (17 families, 4,644 files).

Strategy:
- All 1,341 elbows (Elbow 90 + Elbow non 90)
- Stratified sample of ~1,500 non-elbows (balanced across 15 other families)
- 80% train / 20% val split
- Deterministic seed for reproducibility

Output:
    data/elbow_classifier/
        train/
            elbow/       (symlinks to original xyz)
            not_elbow/
        val/
            elbow/
            not_elbow/
        split_info.json

Usage::

    python -m tools.prepare_elbow_data --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

DATA_ROOT = Path("data/datasets/pipework_full")
OUT_ROOT = Path("data/elbow_classifier")

ELBOW_FAMS = ["Elbow 90", "Elbow non 90"]
NON_ELBOW_FAMS = [
    "Pipe", "Flange", "Flange WN", "BlindFlange", "OrificeFlange",
    "Valve", "Safety Valve", "Tee", "Tee RED", "Cross", "Olet",
    "Reducer CONC", "Reducer ECC", "Reducer Insert", "Strainer",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--non-elbow-target", type=int, default=1500,
                    help="Target count for non-elbows (stratified sample)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # Collect all elbows
    elbow_files = []
    for fam in ELBOW_FAMS:
        files = sorted((DATA_ROOT / fam).glob("*.xyz"))
        elbow_files.extend([(fam, f) for f in files])
    print(f"Total elbows: {len(elbow_files)}")

    # Collect all non-elbows
    non_elbow_by_fam = {}
    total_non = 0
    for fam in NON_ELBOW_FAMS:
        files = sorted((DATA_ROOT / fam).glob("*.xyz"))
        non_elbow_by_fam[fam] = files
        total_non += len(files)
    print(f"Total non-elbows available: {total_non} across {len(NON_ELBOW_FAMS)} families")

    # Stratified sample of non-elbows
    target = min(args.non_elbow_target, total_non)
    per_fam = target // len(NON_ELBOW_FAMS)
    non_elbow_files = []
    for fam, files in non_elbow_by_fam.items():
        n = min(per_fam, len(files))
        sel = rng.choice(len(files), size=n, replace=False)
        non_elbow_files.extend([(fam, files[i]) for i in sel])
    # if under target, sample more from larger families
    if len(non_elbow_files) < target:
        remain = target - len(non_elbow_files)
        pool = [(f, p) for f, ps in non_elbow_by_fam.items() for p in ps
                if (f, p) not in non_elbow_files]
        if pool:
            extra = rng.choice(len(pool), size=min(remain, len(pool)), replace=False)
            non_elbow_files.extend([pool[i] for i in extra])
    print(f"Sampled non-elbows: {len(non_elbow_files)}")

    # 80/20 split
    rng.shuffle(elbow_files)
    rng.shuffle(non_elbow_files)
    n_el_train = int(0.8 * len(elbow_files))
    n_ne_train = int(0.8 * len(non_elbow_files))
    el_train, el_val = elbow_files[:n_el_train], elbow_files[n_el_train:]
    ne_train, ne_val = non_elbow_files[:n_ne_train], non_elbow_files[n_ne_train:]

    print(f"\nSplit:")
    print(f"  Train: {len(el_train)} elbows + {len(ne_train)} non-elbows = {len(el_train) + len(ne_train)}")
    print(f"  Val:   {len(el_val)} elbows + {len(ne_val)} non-elbows = {len(el_val) + len(ne_val)}")

    # Create directory structure with symlinks
    for split_name, el_list, ne_list in [("train", el_train, ne_train), ("val", el_val, ne_val)]:
        for cls, flist in [("elbow", el_list), ("not_elbow", ne_list)]:
            tgt = OUT_ROOT / split_name / cls
            tgt.mkdir(parents=True, exist_ok=True)
            for fam, src in flist:
                # symlink with family prefix to avoid collisions
                link_name = f"{fam.replace(' ', '_')}_{src.name}"
                link = tgt / link_name
                if link.exists():
                    link.unlink()
                # absolute path (Windows symlinks need admin or relative is tricky)
                link.symlink_to(src.resolve())

    # Save split metadata
    info = {
        "seed": args.seed,
        "total_elbows": len(elbow_files),
        "total_non_elbows": len(non_elbow_files),
        "train": {"elbow": len(el_train), "not_elbow": len(ne_train)},
        "val": {"elbow": len(el_val), "not_elbow": len(ne_val)},
        "non_elbow_families": {f: len([x for x in ne_train + ne_val if x[0] == f])
                                for f in NON_ELBOW_FAMS},
    }
    (OUT_ROOT / "split_info.json").write_text(json.dumps(info, indent=2))
    print(f"\nDataset ready at {OUT_ROOT}/")
    print(f"Metadata: {OUT_ROOT / 'split_info.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
