import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import tp

from kjacket.config import Phase1Config
from kjacket.step3c_reducer import detect_reducer

for label, maker, args in (("stubs", tp._make_reducer_stubs, (219.1, 168.3, 400.0)),
                           ("clean", tp._make_reducer, (168.0, 114.3, 300.0))):
    pts = maker(*args)
    red = detect_reducer(pts, Phase1Config())
    print(f"[{label}]",
          None if red is None else
          f"in {red['od_inlet_mm']:.1f} out {red['od_outlet_mm']:.1f} "
          f"len {red['reducer_length_mm']:.1f} conf {red['confidence']:.3f}")
