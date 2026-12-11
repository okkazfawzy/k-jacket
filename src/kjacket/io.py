"""JSON / file helpers shared by pipeline modules."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from .models import ScanMetadata

SUPPORTED_SCAN_EXTS = {".ply", ".obj", ".stl", ".glb", ".gltf", ".pcd", ".off", ".xyz"}


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def write_json(path: str | Path, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=_json_default)


def to_dict(obj: Any) -> Any:
    """Serialize dataclasses (incl. slots) plus numpy scalars safely."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    return obj


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def load_metadata(path: str | Path) -> ScanMetadata:
    data = read_json(path)
    return ScanMetadata(
        job_id=str(data.get("job_id", "")),
        client_code=data.get("client_code"),
        equipment_type_hint=data.get("equipment_type_hint", "unknown"),
        calibration_source=data.get("calibration_source", "none"),
        expected_pipe_outer_diameter_mm=_to_float(data.get("expected_pipe_outer_diameter_mm")),
        depth_unit_scale=_to_float(data.get("depth_unit_scale")),
        camera_model=data.get("camera_model"),
        scan_mode=data.get("scan_mode", "scan"),
        notes=data.get("notes"),
        extra={k: v for k, v in data.items() if k not in _KNOWN_KEYS},
    )


_KNOWN_KEYS = {
    "job_id", "client_code", "equipment_type_hint", "calibration_source",
    "expected_pipe_outer_diameter_mm", "depth_unit_scale", "camera_model",
    "scan_mode", "notes",
}


def _to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def find_scan_file(raw_dir: str | Path) -> Path | None:
    raw = Path(raw_dir)
    for ext in SUPPORTED_SCAN_EXTS:
        for candidate in [raw / ("scan" + ext), raw / ("mesh" + ext), raw / ("point_cloud" + ext)]:
            if candidate.exists():
                return candidate
    for candidate in sorted(raw.iterdir()):
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SCAN_EXTS:
            return candidate
    return None


def ensure_job_layout(job_root: str | Path) -> dict[str, Path]:
    root = Path(job_root)
    layout = {
        "root": root,
        "raw": root / "raw",
        "processed": root / "processed",
        "reports": root / "reports",
        "artifacts": root / "artifacts",
    }
    for p in layout.values():
        os.makedirs(p, exist_ok=True)
    return layout