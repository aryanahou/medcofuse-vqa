#!/usr/bin/env python3
"""Make a self-contained copy of a bundle. A bundle built on Colab points at the notebook's checkpoints on Google
Drive; the copy holds its own weights, so it runs anywhere: on a laptop, in Docker, on a Hugging Face Space.

    python tools/make_portable.py /content/drive/MyDrive/medcofuse_app/models/v4 /content/portable/v4
    python tools/make_portable.py models/v4 /content/portable/v4 --datasets slake pathvqa   # fewer predictors

The weights are converted to .safetensors (same tensors and dtypes, float16 like the checkpoints; unlike a pickled
.pt file it cannot run code when loaded, which matters for files downloaded from the internet). Only the checkpoints
a predictor actually uses (ensemble weight > 0) are copied, each one once. Paths of your Drive are left out.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from medvqa.common import BUNDLE_FILE  # noqa: E402

COPY_FILES = ("answers.json", "SAMPLES.md", "DEMO_CASES.md")      # DEMO_CASES.md and demo/: tools/find_demo_cases.py
COPY_DIRS = ("text_encoder", "samples", "demo")


def convert_checkpoint(src, dst):
    """A notebook checkpoint (flat state dict, .pt) -> .safetensors, tensors unchanged."""
    import torch
    from safetensors.torch import load_file, save_file
    sd = torch.load(src, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    bad = [k for k, v in sd.items() if not isinstance(v, torch.Tensor)]
    if bad:
        raise SystemExit(f"{src}: not a plain state dict (non-tensor entries {bad[:3]})")
    # contiguous copies: safetensors refuses tensors that share memory
    save_file({k: v.detach().contiguous().clone() for k, v in sd.items()}, dst + ".tmp",
              metadata={"format": "pt", "source": os.path.basename(src)})
    back = load_file(dst + ".tmp")
    if set(back) != set(sd) or any(back[k].shape != sd[k].shape or back[k].dtype != sd[k].dtype for k in sd):
        raise SystemExit(f"{src}: the converted file does not match the checkpoint")
    os.replace(dst + ".tmp", dst)


def make_portable(src, dst, datasets=None, fmt="safetensors", log=print):
    """Copy bundle src to dst with its weights. Returns the new bundle.json contents."""
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    with open(os.path.join(src, BUNDLE_FILE), encoding="utf-8") as f:
        meta = json.load(f)
    if datasets:
        unknown = [d for d in datasets if d not in meta["datasets"]]
        if unknown:
            raise SystemExit(f"{src} has no predictor for {unknown}; it has {list(meta['datasets'])}")
        meta["datasets"] = {d: s for d, s in meta["datasets"].items() if d in datasets}
        if meta.get("benchmark"):
            meta["benchmark"]["datasets"] = {d: s for d, s in meta["benchmark"]["datasets"].items() if d in datasets}
    os.makedirs(os.path.join(dst, "weights"), exist_ok=True)
    for name in COPY_FILES:
        if os.path.isfile(os.path.join(src, name)):
            shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
    for name in COPY_DIRS:
        if os.path.isdir(os.path.join(src, name)):
            shutil.copytree(os.path.join(src, name), os.path.join(dst, name), dirs_exist_ok=True)
    if datasets and os.path.isfile(os.path.join(dst, "samples", "samples.json")):
        p = os.path.join(dst, "samples", "samples.json")
        with open(p, encoding="utf-8") as f:
            s = json.load(f)
        for c in s["cases"]:
            if c["dataset"] not in datasets and os.path.isfile(os.path.join(dst, "samples", c["file"])):
                os.remove(os.path.join(dst, "samples", c["file"]))
        s["cases"] = [c for c in s["cases"] if c["dataset"] in datasets]
        with open(p, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)

    names = {}                                  # source checkpoint -> file name in weights/ (one copy each)
    for d, spec in meta["datasets"].items():
        models = {}
        for bb, w in zip(meta["backbones"], spec["ensemble_weights"]):
            if w <= 0:                          # not used by this predictor: not copied
                continue
            m = spec["models"][bb]
            w_src = m["weights"] if os.path.isabs(m["weights"]) else os.path.normpath(os.path.join(src, m["weights"]))
            if not os.path.isfile(w_src):
                raise SystemExit(f"Checkpoint not found: {w_src}")
            if w_src not in names:
                stem = os.path.splitext(os.path.basename(w_src))[0]
                ext = ".safetensors" if fmt == "safetensors" else os.path.splitext(w_src)[1]
                name = stem + ext
                if name in names.values():      # two checkpoints with the same file name in different folders
                    name = f"{stem}-{hashlib.md5(w_src.encode()).hexdigest()[:6]}{ext}"
                names[w_src] = name
                target = os.path.join(dst, "weights", name)
                fresh = os.path.isfile(target) and os.path.getmtime(target) >= os.path.getmtime(w_src)
                if w_src.endswith(".safetensors") or fmt != "safetensors":
                    if not (fresh and os.path.getsize(target) == os.path.getsize(w_src)):
                        log(f"  copying {os.path.basename(w_src)} ({os.path.getsize(w_src) / 1e6:.0f} MB)")
                        shutil.copyfile(w_src, target + ".tmp")
                        os.replace(target + ".tmp", target)
                elif not fresh:
                    log(f"  converting {os.path.basename(w_src)} -> weights/{name} ({os.path.getsize(w_src) / 1e6:.0f} MB)")
                    convert_checkpoint(w_src, target)
            models[bb] = {"weights": f"weights/{names[w_src]}", "use_tta": bool(m.get("use_tta", False))}
        spec["models"] = models
    # weights of an earlier run of this script that are no longer referenced
    for f in os.listdir(os.path.join(dst, "weights")):
        if f not in names.values():
            os.remove(os.path.join(dst, "weights", f))
    meta["portable"] = True
    meta["weights_format"] = fmt
    meta.pop("source_export", None)             # a path on your Drive: not needed, not published
    with open(os.path.join(dst, BUNDLE_FILE), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dst) for f in fs)
    log(f"portable bundle in {dst}: {len(names)} checkpoint(s), {size / 1e9:.2f} GB")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--datasets", nargs="*", default=None, help="keep only these predictors (default: all)")
    ap.add_argument("--format", choices=("safetensors", "pt"), default="safetensors",
                    help="weights format (default safetensors; pt copies the checkpoints as they are)")
    args = ap.parse_args()
    make_portable(args.src, args.dst, args.datasets, args.format)


if __name__ == "__main__":
    main()
