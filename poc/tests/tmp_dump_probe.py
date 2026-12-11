"""Route step3c_reducer._dbg to a file; replay the REAL unit clouds (the exact
tp._make_reducer_* + detect call the unit test makes) and dump both beyond-ends
per side to kjacket_dump.txt for verification of the ratio/bridge gates."""
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BASE))
import numpy as np, tp

from kjacket.config import Phase1Config
import kjacket.step3c_reducer as M

buf = []
M._dbg = lambda *a: buf.append(" ".join(str(x) for x in a))

for name, maker, want in (
        ("clean", tp._make_reducer, (168.0, 114.3)),
        ("stub", tp._make_reducer_stubs, (219.1, 168.3)),
):
    pts = maker(*want, 300.0)
    red = M.detect_reducer(pts, Phase1Config())
    line = "NONE" if red is None else f"in {red['od_inlet_mm']:.1f}/out {red['od_outlet_mm']:.1f}"
    with open("kjacket_dump.txt", "a", encoding="utf-8") as f:
        f.write(f"\n===== {name}: {line} want {want[0]}/{want[1]}\n")
        for b in buf:
            f.write("  " + b + "\n")
        f.flush()
    buf.clear()
print("dumped")
