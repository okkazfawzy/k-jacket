"""Train + evaluate the K-JACKET valve/flange/sleeve class-weighted PointNet.

Phase 1 (preprocess): load each Pipework scan, normalise to mm, align to Z like
the production pipeline, and sample to a fixed per-cloud budget. Results are
cached to ``data/ml_preprocess_vfs.npz`` so alignment is done once.

Phase 2 (train): load the cache, split into train/val, train the class-weighted
PointNet, save weights to ``models/kjacket_vfs.pt`` and report held-out accuracy
+ confusion matrix.

Run (inside the Open3D/torch env .venv310):
    python scripts/train/learned_classifier.py            # train (uses cache)
    python scripts/train/learned_classifier.py --preprocess-only
    python scripts/train/learned_classifier.py --no-save
"""
import argparse
import json
import pathlib
import random
import sys

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from kjacket.ml_classify import (  # noqa: E402
    CLASSES, CLASS_TO_IDX, DEFAULT_WEIGHTS,
    build_tensors, train_model, predict, set_seed,
)

FAMILY_MAP = {
    "Valve": "valve", "Safety Valve": "valve",
    "Flange": "flange", "Flange WN": "flange", "BlindFlange": "flange", "OrificeFlange": "flange",
    "Pipe": "sleeve",
}
MODEL_DIR = REPO / "models"
MODEL_PATH = MODEL_DIR / "kjacket_vfs.pt"
CACHE_PATH = REPO / "data" / "ml_preprocess_vfs.npz"


def _fast_load(path):
    arr = np.loadtxt(str(path), ndmin=2)[:, :3]
    return arr.astype(np.float64)


def preprocess(root, n_points, seed, cache_path):
    samples = []
    for dirname, cls in FAMILY_MAP.items():
        for f in sorted((root / dirname).glob("*.xyz")):
            samples.append((str(f), CLASS_TO_IDX[cls]))
    random.Random(seed).shuffle(samples)

    from kjacket.validation_pipework import normalize_units
    from kjacket.step3_classify import _pca_eigensystem, _rotate_to_z, align_to_z, choose_axis

    rng = np.random.default_rng(seed)
    pts_all = np.zeros((len(samples)), dtype=object)
    lab_all = np.zeros(len(samples), dtype=np.int64)
    # object id = file name with the trailing "view" index stripped (Valve_100_1 -> Valve_100):
    # multiple scans of the same physical part must never cross the train/val split.
    obj_all = np.zeros(len(samples), dtype=object)
    files = []
    for i, (f, lab) in enumerate(samples):
        pts = normalize_units(_fast_load(f))
        eigvals, eigvecs = _pca_eigensystem(pts)
        axis, _s, _c, _d = choose_axis(pts, eigvals, eigvecs)
        aligned = align_to_z(pts, _rotate_to_z(axis))
        aligned = aligned - aligned.mean(axis=0)
        span = float(np.max(aligned.max(0) - aligned.min(0))) or 1.0
        aligned = aligned / span
        m = len(aligned)
        if m <= n_points:
            idx = rng.integers(0, m, size=n_points)
        else:
            idx = rng.choice(m, size=n_points, replace=False)
        pts_all[i] = aligned[idx].astype(np.float32)
        lab_all[i] = lab
        obj_all[i] = pathlib.Path(f).stem.rsplit("_", 1)[0]
        files.append(f)
        if (i + 1) % 400 == 0:
            print(f"  preprocessed {i+1}/{len(samples)}")

    np.savez_compressed(cache_path, points=np.stack(pts_all), labels=lab_all, objects=obj_all)
    print(f"cached {len(samples)} scans -> {cache_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO / "data" / "datasets" / "pipework"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-points", type=int, default=2048)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--preprocess-only", action="store_true")
    ap.add_argument("--overwrite-cache", action="store_true")
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()

    set_seed(args.seed)
    root = pathlib.Path(args.data)

    if args.preprocess_only or not CACHE_PATH.exists() or args.overwrite_cache:
        print("preprocessing (may take several minutes) ...")
        preprocess(root, args.n_points, args.seed, CACHE_PATH)
        if args.preprocess_only:
            return

    cache = np.load(CACHE_PATH, allow_pickle=True)
    pts = cache["points"]   # (N, 3, n_points)
    labels = cache["labels"]
    objects = cache["objects"]
    print(f"cache: {pts.shape} scans, {len(set(objects.tolist()))} unique objects")

    n = len(pts)
    uniq_all = sorted(set(objects.tolist()))

    def run_once(seed):
        # split BY OBJECT so multiple scans (views) of the same physical part
        # never cross the train/val boundary (avoids leakage that inflates acc).
        random.Random(seed).shuffle(uniq_all)
        n_val_objs = max(1, round(len(uniq_all) * args.val_frac))
        val_objs = set(uniq_all[:n_val_objs])
        val_mask = np.array([o in val_objs for o in objects])
        tr_idx = np.where(~val_mask)[0]
        val_idx = np.where(val_mask)[0]

        tp = torch.from_numpy(np.transpose(pts[tr_idx], (0, 2, 1))).contiguous()
        tl = torch.from_numpy(labels[tr_idx]).long()
        vp = torch.from_numpy(np.transpose(pts[val_idx], (0, 2, 1))).contiguous()
        vl = torch.from_numpy(labels[val_idx]).long()

        model, history = train_model(
            tp, tl, vp, vl,
            epochs=args.epochs, batch_size=args.batch,
            weights=DEFAULT_WEIGHTS, seed=seed, progress=False,
        )

        probs = predict(vp, model)
        pred = probs.argmax(axis=1)
        y = vl.numpy()
        acc = float((pred == y).mean())

        nc = len(CLASSES)
        conf = np.zeros((nc, nc), dtype=int)
        for t, p in zip(y, pred):
            conf[t, p] += 1

        per = {}
        for i, c in enumerate(CLASSES):
            col = conf[:, i].sum()
            row = conf[i].sum()
            per[c] = {"precision": float(conf[i, i] / col) if col else 0.0,
                      "recall": float(conf[i, i] / row) if row else 0.0,
                      "support": int(row)}

        print(f"  seed {seed:>2}  val_acc={acc:.2%}  "
              f"(sleeve {per['sleeve']['recall']:.0%} / flange {per['flange']['recall']:.0%} / "
              f"valve {per['valve']['recall']:.0%})  val={len(vp)} scans")
        return model, {"val_acc": acc, "confusion": conf, "per_class": per,
                       "history": history, "train_size": len(tp), "val_size": len(vp),
                       "seed": seed}

    # Train the chosen/first split once and print its per-split detail.
    first = run_once(args.seed)
    model, first_res = first
    conf = first_res["confusion"]
    per = first_res["per_class"]
    acc = first_res["val_acc"]
    print(f"\nFirst split (seed {args.seed}) VAL accuracy: {acc:.2%}")
    hdr = "        " + " ".join(f"{c:>8}" for c in CLASSES)
    print(hdr)
    for i, c in enumerate(CLASSES):
        print(f"{c:>8} " + " ".join(f"{conf[i][j]:>8}" for j in range(len(CLASSES))))
    for c in CLASSES:
        p = per[c]
        print(f"{c:<8} prec={p['precision']:.2%} recall={p['recall']:.2%} n={p['support']}")

    # Repeated random object-splits for a stable accuracy with confidence bounds.
    accs = [first_res["val_acc"]]
    if args.repeats > 1:
        print(f"\nRepeated object-split evaluation ({args.repeats} seeds):")
        for r in range(1, args.repeats):
            _, res = run_once(args.seed + r * 1000)
            accs.append(res["val_acc"])
        mean = float(np.mean(accs))
        std = float(np.std(accs))
        print(f"\nACCURACY across {args.repeats} object-splits: {mean:.2%} +/- {std:.2%}  "
              f"(range {min(accs):.2%}..{max(accs):.2%})")
        print(f"  per-seed: {[round(a, 4) for a in accs]}")

    if not args.no_save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        state = {"state_dict": model.state_dict(), "classes": CLASSES,
                 "val_acc": acc, "epochs": args.epochs, "n_points": args.n_points,
                 "train_size": first_res["train_size"], "val_size": first_res["val_size"],
                 "history": first_res["history"], "seed": args.seed,
                 "n_repeats": args.repeats, "mean_acc": float(np.mean(accs))}
        torch.save(state, str(MODEL_PATH))
        print(f"saved model -> {MODEL_PATH}")

    out = {"val_acc": first_res["val_acc"],
           "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
           "n_repeats": args.repeats,
           "confusion": {"rows": CLASSES, "matrix": conf.tolist()},
           "per_class": per, "train_size": first_res["train_size"],
           "val_size": first_res["val_size"],
           "seed_accs": [round(a, 4) for a in accs]}
    pathlib.Path(REPO / "data" / "validation_report_ml.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote data/validation_report_ml.json")


if __name__ == "__main__":
    main()
