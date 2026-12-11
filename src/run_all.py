import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("E:/poc")
PY = sys.executable


def run(args, env_bat=False):
    print(">>>", " ".join(args))
    if env_bat:
        subprocess.run(
            ["cmd", "/c", "call run_env.bat " + " ".join(args)],
            cwd=ROOT, check=True, encoding="utf-8",
        )
        return
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    subprocess.run([PY, *args], cwd=ROOT, check=True, encoding="utf-8", env=env)


def main():
    ap = argparse.ArgumentParser(description="End-to-end adaptive pipeline")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--rebuild-mesh", action="store_true")
    ap.add_argument("--rebuild-vlm", action="store_true")
    ap.add_argument("--mc", type=int, default=256)
    ap.add_argument("--no-remove-bg", action="store_true", help="pass through to TripoSR (clean-background inputs)")
    ap.add_argument("--mesh", default=None, help="use existing mesh (skip TripoSR)")
    args = ap.parse_args()

    images = [str(Path(p)) for p in args.images]
    first = Path(images[0])
    stem = Path(args.mesh).stem if args.mesh else first.stem
    mesh_path = Path(args.mesh) if args.mesh else ROOT / "out/mesh" / (stem + ".obj")

    vlm_report = ROOT / "reports/step1b_vlm.json"
    s3_report = ROOT / "reports/step3_ransac.json"

    if not mesh_path.exists() or args.rebuild_mesh:
        cmd = ["src/tsr/run.py", first.as_posix(), "--output-dir", "out/mesh_work",
               "--mc-resolution", str(args.mc)]
        if args.no_remove_bg:
            cmd.append("--no-remove-bg")
        run(cmd)
        src = ROOT / "out/mesh_work/0/mesh.obj"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, mesh_path)
        print("MESH", mesh_path)

    if not vlm_report.exists() or args.rebuild_vlm:
        run(["src/step1b_vlm.py", first.as_posix(), "--out", "reports"], env_bat=True)

    context = {
        "stem": stem,
        "mesh": str(mesh_path).replace("\\", "/").replace("E:/poc/", ""),
        "mesh_name": mesh_path.name,
        "images": images,
        "n": len(images),
    }
    (ROOT / "reports/context.json").write_text(json.dumps(context, indent=2), encoding="utf-8")

    run(["src/step3_ransac.py", mesh_path.as_posix(), "--out", "reports"])
    prof_path = ROOT / "out" / "mesh" / (stem + ".json")
    step4_args = ["src/step4_views.py", "--mesh", mesh_path.as_posix(),
                  "--report", s3_report.as_posix(),
                  "--images", *images, "--out-dir", "out"]
    if prof_path.exists():
        step4_args += ["--profile", prof_path.as_posix()]
    run(step4_args)
    run(["src/step4b_spin.py", "--mesh", mesh_path.as_posix(), "--report", s3_report.as_posix()])
    run(["src/step4c_explode.py", "--mesh", mesh_path.as_posix(), "--report", s3_report.as_posix()])
    run(["src/step5_report.py", "--mesh", mesh_path.as_posix()])

    fc = r"C:\Users\alifa\AppData\Local\FreeCAD\FreeCAD_1.1.3-Windows-x86_64-py311\bin\FreeCADCmd.exe"
    venv_py = ROOT / ".venv/Scripts/python.exe"
    if os.path.exists(fc) and prof_path.exists() and venv_py.exists():
        cad_out = ROOT / "out/cad"
        cad_out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["STEP6_OUT"] = str(cad_out)
        env["STEP6_PROFILE"] = str(prof_path)
        subprocess.run(
            [fc, "-c", "exec(open(r'E:/poc/src/step6_cad.py', encoding='utf-8').read())"],
            cwd=ROOT, env=env, encoding="utf-8", timeout=600,
        )
        subprocess.run([str(venv_py), "src/step6_render.py", str(cad_out)],
                       cwd=ROOT, encoding="utf-8")
    else:
        print("SKIP step6 (FreeCAD or profile missing)")

    print("ALL DONE  mode=", "quad" if len(images) >= 3 else "single", "n=", len(images))


if __name__ == "__main__":
    main()