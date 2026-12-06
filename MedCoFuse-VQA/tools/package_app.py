#!/usr/bin/env python3
"""Make the downloadable app: one zip with the web app, a model bundle with its weights (.safetensors) and the
double-click launchers. Whoever downloads it unzips it and double-clicks "Start on Windows.bat" or
"Start on Mac.command" (Linux: sh start.sh). It runs on the CPU, or on an NVIDIA GPU when PyTorch has CUDA, and needs
no Google Drive, Colab or Hugging Face account. The first start installs the Python libraries (internet, about 1 GB).

    python tools/package_app.py models/v7_1 /content/MedCoFuse-VQA_v7_1.zip
    python tools/package_app.py models/v7_1 out.zip --stage /content/pkg     # keep the unzipped copy in /content/pkg

Before zipping, the copied bundle is loaded from its converted files and its sample questions are asked again
(tools/publish.py's check); it stops if any answer changes.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from make_portable import make_portable  # noqa: E402

TOP = "MedCoFuse-VQA"                     # the folder the zip unpacks to
APP_FILES = ("START HERE.txt", "Start on Windows.bat", "Start on Mac.command", "start.sh", "launch.py", "server.py",
             "requirements.txt")
APP_DIRS = ("medvqa", "static")
EXECUTABLE = ("Start on Mac.command", "start.sh", "launch.py", "server.py")
STORED = (".safetensors", ".pt", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".zip")


def log(*a):
    print(*a, flush=True)


def copy_app(dst):
    for f in APP_FILES:
        shutil.copyfile(os.path.join(ROOT, f), os.path.join(dst, f))
    for d in APP_DIRS:
        shutil.copytree(os.path.join(ROOT, d), os.path.join(dst, d),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def write_zip(src_dir, zpath, top=TOP):
    """Unix permissions are stored, so that the Mac and Linux launchers stay executable after unzipping."""
    tmp = zpath + ".tmp"
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for root, dirs, files in os.walk(src_dir):
            dirs.sort()
            for f in sorted(files):
                p = os.path.join(root, f)
                rel = os.path.relpath(p, src_dir).replace(os.sep, "/")
                info = zipfile.ZipInfo(f"{top}/{rel}", date_time=time.localtime(max(os.path.getmtime(p), 315532800))[:6])
                info.create_system = 3
                info.external_attr = (0o100000 | (0o755 if f in EXECUTABLE else 0o644)) << 16
                info.compress_type = zipfile.ZIP_STORED if f.lower().endswith(STORED) else zipfile.ZIP_DEFLATED
                with open(p, "rb") as fi, z.open(info, "w", force_zip64=True) as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
    os.replace(tmp, zpath)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", help="a bundle folder (tools/build_bundle.py output), e.g. models/v7_1")
    ap.add_argument("out", help="the zip to write")
    ap.add_argument("--id", default=None, help="bundle id in the app (default: the bundle folder's name)")
    ap.add_argument("--stage", default=None, help="where to assemble the app before zipping (default: a temp folder)")
    ap.add_argument("--datasets", nargs="*", default=None, help="keep only these predictors (default: all)")
    ap.add_argument("--no-verify", action="store_true", help="skip re-asking the sample questions")
    args = ap.parse_args()

    bid = args.id or os.path.basename(os.path.normpath(args.bundle))
    stage = os.path.abspath(args.stage or tempfile.mkdtemp(prefix="medvqa_pkg_"))
    app = os.path.join(stage, TOP)
    if os.path.isdir(app):
        shutil.rmtree(app)
    os.makedirs(os.path.join(app, "models"))
    log(f"[1/4] app files -> {app}")
    copy_app(app)
    log(f"[2/4] model bundle '{bid}' with its weights as .safetensors")
    make_portable(args.bundle, os.path.join(app, "models", bid), args.datasets, log=log)
    with open(os.path.join(app, "app.json"), "w") as f:
        json.dump({"about": "This copy of the app carries its model in models/ and downloads nothing.",
                   "hub": None, "revision": None, "default_model": bid, "bundles": None}, f, indent=1)
    if args.no_verify:
        log("[3/4] check skipped")
    else:
        log("[3/4] loading the copied bundle and asking its sample questions again")
        from publish import verify_bundle
        verify_bundle(os.path.join(app, "models"), bid)
    log(f"[4/4] zipping -> {args.out}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_zip(app, os.path.abspath(args.out))
    log(f"done: {args.out} ({os.path.getsize(args.out) / 1e9:.2f} GB). Unzip it anywhere and double-click "
        "'Start on Windows.bat' or 'Start on Mac.command' (Linux: sh start.sh).")


if __name__ == "__main__":
    main()
