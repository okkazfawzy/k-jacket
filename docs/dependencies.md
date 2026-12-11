# Dependencies

Runtime requirements for the current `kjacket` pipeline (deterministic, offline).

## Core (declared in `pyproject.toml`)
- `numpy`
- `scipy`
- `trimesh`
- `open3d` (Python < 3.13 only)

## CAD export — Python 3.13 global stack
- `cadquery` (STEP, AP214)
- `ezdxf` (DXF R2000)

## Reconstruction — Python 3.10 (`\.venv310`)
- `open3d` (revolved shell / Poisson mesh). Already bootstrapped with `pip install -e .`.

## Environments on this machine
- **Python 3.13** (global `python`): numpy, scipy, trimesh, cadquery, ezdxf, pyvista.
- **Python 3.10** (`.venv310`): open3d 0.19 + scipy; kjacket installed editable.

> `open3d` is unavailable for Python 3.13; run `python -m kjacket recon` under `.venv310`.

## Optional / future (not required for MVP)
- `pyvista` — local 3D viewer (Phase 5).
- Point-cloud learning backbones (PointNet++ / DGCNN) and public datasets (Pipework / DeepPipes / Industrial3D) — only if we move to ML-based detection.

## Not part of the current pipeline (legacy prototype)
- `freecad` / `tools/FreeCAD_*` binaries
- `torch` / `transformers` / VLM weights (`data/models/qwen25vl3b_awq`)
- `rembg` / `xatlas` / `moderngl` / `tsr` (image-to-3D)
