import json, pathlib
from kjacket.validation_pipework import FAMILIES, run_validation

s = run_validation("data/datasets/pipework", per_family=30, seed=1, verbose=False)

out = {
    "n": s.n,
    "accuracy": s.accuracy,
    "per_class": s.per_class,
    "confusion": {"rows": FAMILIES, "matrix": s.confusion},
    "skipped": s.skipped,
}
pathlib.Path("data/validation_report_geo_baseline.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8"
)

print(f"n={s.n} acc={s.accuracy:.2%} skipped={len(s.skipped)}")
hdr = "        " + " ".join(f"{r:>8}" for r in FAMILIES)
print(hdr)
for i, r in enumerate(FAMILIES):
    print(f"{r:>8} " + " ".join(f"{s.confusion[i][j]:>8}" for j in range(4)))
for fam in FAMILIES:
    d = s.per_class[fam]
    print(f"{fam:<8} prec={d['precision']:.2%} recall={d['recall']:.2%} n={d['support']}")
