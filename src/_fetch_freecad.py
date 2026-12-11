import urllib.request
import os
import sys
import shutil

URL = "https://github.com/FreeCAD/FreeCAD/releases/download/1.1.3/FreeCAD_1.1.3-Windows-x86_64-py311.7z"
DST = "E:/poc/tools/FreeCAD_1.1.3-Windows-x86_64-py311.7z"
os.makedirs("E:/poc/tools", exist_ok=True)


def hook(count, block, total):
    pct = int(count * block / total * 100)
    sys.stdout.write("\rDownloading FreeCAD: %d%%" % pct)
    sys.stdout.flush()


if not os.path.exists(DST) or os.path.getsize(DST) < 380_000_000:
    urllib.request.urlretrieve(URL, DST, reporthook=hook)
print("\nDownload done, size MB", round(os.path.getsize(DST) / 1e6, 1))

import py7zr

SEVENZR = "E:/poc/tools/7zr.exe"
if not os.path.exists(SEVENZR):
    urllib.request.urlretrieve("https://www.7-zip.org/a/7zr.exe", SEVENZR)
    print("7zr downloaded")

import subprocess

r = subprocess.run(
    [SEVENZR, "x", DST, "-oE:/poc/tools/", "-y"],
    capture_output=True,
    text=True,
)
print("extract rc", r.returncode)
if r.returncode != 0:
    print(r.stderr[-1500:])
    sys.exit(1)
print("Extracted")
if os.path.exists(DST):
    os.remove(DST)
print("Cleanup ok")