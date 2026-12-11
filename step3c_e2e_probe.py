"""Reproduce the e2e clean-cone edge when the cloud passes the real 4mm voxel
downsample + align path (the unit path skips it, which is why direct detect
gives good OD but e2e does not)."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import trimesh

from kjacket.config import Phase1Config, Phase2Config
from kjacket.pipeline2 import run_phase2
from kjacket.phase_wrap import run_pipeline
import tests.test_phase2 as tp

pts = tp._make_reducer(168.0, 114.3, 300.0)
cfg1 = Phase1Config(voxel_mm=4.0, normal_align=True)
svg, meta = tp._phase1(pts, cfg1)

red = meta.get("reducer")
if red is None:
    print("no reducer at phase1")
else:
    print(f"phase1 reducer -> in {red['od_inlet_mm']:.1f} out {red['od_outlet_mm']:.1f} "
          f"len {red['reducer_length_mm']:.1f}")
