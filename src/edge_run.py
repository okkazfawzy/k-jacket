import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import trimesh

ROOT = Path("E:/poc")
PY = ROOT / ".venv/Scripts/python.exe"
FC = r"C:\Users\alifa\AppData\Local\FreeCAD\FreeCAD_1.1.3-Windows-x86_64-py311\bin\FreeCADCmd.exe"


def run(args, job, tag, fail_ok=False):
    print(">>>", " ".join(args))
    try:
        r = subprocess.run(
            [str(PY), *args], cwd=ROOT, check=True, encoding="utf-8", timeout=1800
        )
        job.setdefault("steps", {})[tag] = {"ok": True, "cmd": " ".join(args), "rc": r.returncode}
        return True
    except Exception as e:
        job.setdefault("steps", {})[tag] = {"ok": False, "error": str(e), "cmd": " ".join(args)}
        return False if not fail_ok else True


def main():
    ap = argparse.ArgumentParser(description="Edge mesh-first drawing pipeline (no photos, no TripoSR)")
    ap.add_argument("mesh", help="input mesh: OBJ/PLY/STL/GLB (.mm assumed)")
    ap.add_argument("--name", default=None, help="part/job name (default: filename stem)")
    ap.add_argument("--jobs-root", default=str(ROOT / "out/jobs"))
    ap.add_argument("--format", default="A3", help="sheet format preference (stored in manifest)")
    ap.add_argument("--axis", default=None, help="override revolve axis as 'x,y,z'")
    ap.add_argument("--bins", type=int, default=400)
    args = ap.parse_args()

    src = Path(args.mesh)
    if not src.exists():
        sys.exit("mesh not found: " + str(src))
    name = args.name or src.stem
    job_id = name + "-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    job = {
        "id": job_id,
        "part": name,
        "source_mesh": str(src.resolve()),
        "input_format": src.suffix.lstrip(".").upper(),
        "units": "mm", "sheet_format": args.format,
        "started": datetime.now().isoformat(timespec="seconds"),
        "steps": {}, "artifacts": [], "status": "running",
    }
    jroot = Path(args.jobs_root) / job_id
    d_mesh, d_rep, d_cad = jroot / "mesh", jroot / "reports", jroot / "cad"
    for d in (jroot, d_mesh, d_rep, d_cad, jroot / "views", jroot / "dxf", jroot / "spin"):
        d.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(str(src), force="mesh")
    mesh.fix_normals()
    canonical = d_mesh / (name + ".obj")
    mesh.export(str(canonical))
    try:
        vol = float(mesh.volume)
    except Exception:
        vol = None
    ingest = {
        "format": job["input_format"], "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)), "watertight": bool(mesh.is_watertight),
        "extents_mm": [round(float(x), 4) for x in mesh.extents],
        "bbox": [[round(float(x), 4) for x in row] for row in mesh.bounds],
        "volume_mm3": round(vol, 4) if vol else None,
    }
    (d_mesh / "ingest.json").write_text(json.dumps(ingest, indent=2), encoding="utf-8")
    job["ingest"] = ingest

    ok = True
    ok &= run(["src/step3_ransac.py", str(canonical), "--out", str(d_rep)], job, "ransac")
    profile = d_mesh / (name + "_profile.json")
    prof_args = ["src/step3b_profile.py", "--mesh", str(canonical),
                 "--report", str(d_rep / "step3_ransac.json"), "--out", str(profile),
                 "--bins", str(args.bins)]
    if args.axis:
        prof_args += ["--axis", args.axis]
    ok &= run(prof_args, job, "profile")

    s3rep = d_rep / "step3_ransac.json"
    ok &= run(["src/step4_views.py", "--mesh", str(canonical), "--report", str(s3rep),
               "--images", "none", "none", "none", "--out-dir", str(jroot)], job, "views")
    run(["src/step4b_spin.py", "--mesh", str(canonical), "--report", str(s3rep),
         "--out", str(jroot / "spin")], job, "spin", fail_ok=True)
    run(["src/step4c_explode.py", "--mesh", str(canonical), "--report", str(s3rep),
         "--out", str(jroot / "exploded.png")], job, "exploded", fail_ok=True)

    did_cad = False
    if os.path.exists(FC) and profile.exists():
        env = dict(os.environ)
        env["STEP6_OUT"] = str(d_cad)
        env["STEP6_PROFILE"] = str(profile)
        try:
            subprocess.run([FC, "-c", "exec(open(r'E:/poc/src/step6_cad.py', encoding='utf-8').read())"],
                           cwd=ROOT, env=env, encoding="utf-8", timeout=900)
            cad_step = Path(d_cad / "flange_stepped.step")
            if cad_step.exists():
                shutil.copyfile(cad_step, d_cad / (name + ".step"))
            subprocess.run([str(PY), "src/step6_render.py", str(d_cad)],
                           cwd=ROOT, encoding="utf-8", timeout=600)
            job["steps"]["cad"] = {"ok": True}
            did_cad = True
        except Exception as e:
            job["steps"]["cad"] = {"ok": False, "error": str(e)}
    else:
        job["steps"]["cad"] = {"ok": False, "error": "FreeCAD or profile missing"}

    qa = build_qa(ingest, d_cad, did_cad)
    (jroot / "qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    job["qa"] = qa

    for p in sorted(jroot.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(jroot)).replace("\\", "/")
            job["artifacts"].append({"path": rel, "bytes": p.stat().st_size})

    job["status"] = "done" if ok else "partial"
    job["finished"] = datetime.now().isoformat(timespec="seconds")
    (jroot / "manifest.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    print("JOB", job_id, "STATUS", job["status"], "->", jroot)


def build_qa(ingest, d_cad, did_cad):
    qa = {"cad_built": did_cad, "mesh": ingest}
    vol, bb = None, None
    logp = d_cad / "cad.log"
    if logp.exists():
        import re
        txt = logp.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"solid valid (\w+) vol ([\d.]+)", txt)
        if m:
            vol = float(m.group(2))
        mb = re.search(r"bbox\s*\[([-\d.,\s]+)\]", txt)
        if mb:
            try:
                v = [float(x) for x in mb.group(1).split(",")]
                bb = [min(v[0], v[3]), min(v[1], v[4]), min(v[2], v[5]),
                      max(v[0], v[3]), max(v[1], v[4]), max(v[2], v[5])]
            except Exception:
                bb = None
    qa["solid"] = {"volume_mm3": round(vol, 4) if vol else None, "bbox": bb}
    mv = ingest.get("volume_mm3")
    if vol and mv:
        qa["volume_ratio_solid_to_mesh"] = round(vol / mv, 4)
    else:
        qa["volume_ratio_solid_to_mesh"] = None
    return qa


if __name__ == "__main__":
    main()