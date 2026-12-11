"""Combined-rule search for the elbow detector on real Pipework.

Reads the file-keyed measured table (artifacts/bend_angle.json, produced by
exp_bend_angle) and brute-force searches gate thresholds for a decision rule
that keeps high recall on real elbows while minimising false positives on the
other 15 families.

Usage::

    python -m tools.rand_join_search
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ELBOW_FAMS = {"Elbow 90", "Elbow non 90"}
CACHE = Path("artifacts")


def rows_from(table: dict) -> list[dict]:
    out = []
    for fam, blk in table.items():
        for r in blk["rows"]:
            r = dict(r)
            r["fam"] = fam
            out.append(r)
    return out


def classify(row: dict, g, base) -> bool:
    if row["Rc_r"] < base["ratio_edge"] or row["Rc_r"] > g["ratio_upper"]:
        return False
    if row["torus_rel"] is None or row["torus_rel"] > g["torus_rel"]:
        return False
    if not (g["span_min"] <= row["span_deg"] <= 300.0):
        return False
    if not (g["bend_min"] <= row["bend"] <= g["bend_max"]):
        return False
    if row["cons"] < g["cons"]:
        return False
    if row["coverage"] < g["cov"]:
        return False
    return True


def main() -> int:
    table = json.loads((CACHE / "bend_angle.json").read_text())
    rows = rows_from(table)
    elbows = [r for r in rows if r["fam"] in ELBOW_FAMS]
    nons = [r for r in rows if r["fam"] not in ELBOW_FAMS]
    print(f"elbows={len(elbows)} non-elbows={len(nons)}")

    base = {"ratio_edge": 1.45}
    grid = dict(
        ratio_upper=[12.0, 20.0, 30.0],
        torus_rel=[0.10, 0.15, 0.20, 0.30],
        span_min=[10.0, 15.0, 20.0],
        bend_min=[10.0, 15.0, 20.0],
        bend_max=[180.0, 200.0, 250.0],
        cons=[0.0, 0.30, 0.40, 0.50, 0.60],
        cov=[0.0, 0.10, 0.15],
    )
    results = []
    for combo in itertools.product(*grid.values()):
        g = dict(zip(grid, combo))
        n_el = sum(classify(r, g, base) for r in elbows)
        n_ns = sum(classify(r, g, base) for r in nons)
        recall = n_el / len(elbows)
        fp_rate = n_ns / len(nons)
        results.append((recall, fp_rate, n_el, n_ns, g))

    # Pareto frontier: for each recall bucket, the lowest fp
    frontier = []
    for recall, fp, n_el, n_ns, g in sorted(results, key=lambda t: (-t[0], t[1])):
        if all(not (recall >= fr - 1e-9 and fp <= ff - 0) for fr, ff, *_ in frontier):
            frontier.append((recall, fp, n_el, n_ns, g))
    # pick dominated-free frontier by (recall up, fp down)
    pareto = []
    for cand in sorted(frontier, key=lambda t: t[0], reverse=True):
        if not any(cand[1] <= p[1] and cand[0] >= p[0] and cand != p for p in pareto):
            pareto.append(cand)
    pareto.sort(key=lambda t: (-t[0], t[1]))
    print("\nPareto frontier (recall | fp | elbows | fp_count | gates):")
    for recall, fp, n_el, n_ns, g in pareto[:15]:
        sign = "+bend+cons" if (g["bend_min"] > 0 or g["cons"] > 0) else "torisonly"
        print(f"  R={recall:.2f}  FP={fp:.3f} ({n_el}/{len(elbows)}p, {n_ns}/{len(nons)}fp) "
              f"torus={g['torus_rel']:.2f} Rcru={g['ratio_upper']:.0f} "
              f"bend=[{g['bend_min']:.0f},{g['bend_max']:.0f}] cons={g['cons']:.2f} "
              f"cov={g['cov']:.2f} span>={g['span_min']:.0f}  [{sign}]")

    # comparable "torus-only" baseline (no bend/cons requirement)
    print("\nbest torus-only rules (ignoring bend/cons):")
    best_t = []
    for combo in itertools.product(grid["ratio_upper"], grid["torus_rel"],
                                   grid["span_min"], [0.0], [200.0], [0.0], [0.0]):
        g = dict(zip(grid, combo))
        n_el = sum(classify(r, g, base) for r in elbows)
        n_ns = sum(classify(r, g, base) for r in nons)
        best_t.append((n_el / len(elbows), n_ns / len(nons), n_el, n_ns, g))
    best_t.sort(key=lambda t: (-t[0], t[1]))
    for recall, fp, n_el, n_ns, g in best_t[:5]:
        print(f"  R={recall:.2f}  FP={fp:.3f} ({n_el}/{len(elbows)}p, {n_ns}/{len(nons)}fp) "
              f"torus={g['torus_rel']:.2f} Rcru={g['ratio_upper']:.0f} span>={g['span_min']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())