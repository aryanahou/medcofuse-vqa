#!/usr/bin/env python3
"""Publish the app so that anyone can use it without your Google Drive.

* The model bundles (weights as .safetensors, sample cases, tokenizer files) go to a Hugging Face model repository.
* The app goes to a Hugging Face Space: a free website (Docker, CPU) that downloads the bundle from that repository.
* app.json of this folder is updated to point at the repository, so a copy of this folder, or a clone of the Space,
  started with `python server.py` downloads the same model.

    python tools/publish.py models/v4 --repo medcofuse-vqa --space medcofuse-vqa
    python tools/publish.py models/v4 models/v5 --default v5 --repo medcofuse-vqa --space medcofuse-vqa
    python tools/publish.py models/v4 --repo medcofuse-vqa --space medcofuse-vqa --dry-run   # prepare, upload nothing

Needs huggingface_hub, torch and safetensors (Colab has them) and a Hugging Face access token with write permission
in HF_TOKEN (on Colab: a secret named HF_TOKEN), or from `hf auth login`. Before uploading, every bundle is loaded
from its converted files and its sample questions are asked again; the upload stops if any answer differs.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from make_portable import make_portable                         # noqa: E402
from medvqa.common import BUNDLE_FILE, DATASET_INFO, ordered_datasets  # noqa: E402

SPACE_FILES = ("server.py", "requirements.txt", "Dockerfile", ".dockerignore")
SPACE_DIRS = ("medvqa", "static", "tools", "deploy")
DATASETS_ON_HUB = ("BoKelvin/SLAKE", "flaviagiammarino/vqa-rad", "flaviagiammarino/path-vqa")


def log(*a):
    print(*a, flush=True)


def qualify(name, user):
    return name if "/" in name else f"{user}/{name}"


def space_host(space_id):
    return re.sub(r"[^a-z0-9-]", "-", space_id.lower().replace("/", "-")) + ".hf.space"


# --- checks ----------------------------------------------------------------------------------------------------------
def verify_bundle(stage_root, bid, max_cases=6):
    """Load the converted bundle with the app's engine and ask its sample questions again."""
    from medvqa.common import answers_match, read_samples
    from medvqa.engine import Engine
    eng = Engine(stage_root)
    eng.load_bundle(bid)
    cases = read_samples(os.path.join(stage_root, bid))
    if not cases:
        log(f"  {bid}: loads (strict check of every checkpoint); no sample cases to re-ask")
        return
    by_ds = {}
    for c in cases:
        by_ds.setdefault(c["dataset"], []).append(c)
    picked = [c for cs in by_ds.values() for c in cs[:max(1, max_cases // len(by_ds))]]
    n = bad = 0
    for c in picked:
        with open(c["path"], "rb") as f:
            img = eng.prepare(f.read(), c["file"])
        qs = c["questions"]
        res = eng.predict(img, [q["question"] for q in qs], c["dataset"])
        for q, r in zip(qs, res):
            n += 1
            if not answers_match(r["answer"], q["answer"]):
                bad += 1
                log(f"  !! {c['id']}: '{q['question']}' -> '{r['answer']}', expected '{q['answer']}'")
    log(f"  {bid}: loads on {eng.device}; {n - bad}/{n} sample answers as expected")
    if bad:
        raise SystemExit(f"{bid}: the converted bundle does not reproduce its sample answers; not uploading.")
    del eng


# --- generated files -------------------------------------------------------------------------------------------------
def pins(meta):
    """deploy/ requirement pins from the versions the bundle was built with (bundle.json -> "versions")."""
    v = meta.get("versions") or {}
    clean = {k: re.sub(r"\+.*$", "", str(v[k])) for k in ("torch", "torchvision", "timm", "transformers") if v.get(k)}
    py = re.match(r"(\d+\.\d+)", str(v.get("python", "")))
    return clean, (py.group(1) if py else None)


def write_deploy(space, meta):
    clean, py = pins(meta)
    dep = os.path.join(space, "deploy")
    if clean.get("torch"):
        with open(os.path.join(dep, "torch.txt"), "w") as f:
            f.write("# CPU builds of PyTorch, from https://download.pytorch.org/whl/cpu (written by tools/publish.py)\n"
                    f"torch=={clean['torch']}\n"
                    + (f"torchvision=={clean['torchvision']}\n" if clean.get("torchvision") else "torchvision\n"))
    req = os.path.join(dep, "requirements.txt")
    with open(req) as f:
        lines = f.read().splitlines()
    for k in ("timm", "transformers"):
        if clean.get(k):
            lines = [f"{k}=={clean[k]}" if re.match(rf"{k}\s*(==|>=|$)", ln) else ln for ln in lines]
    with open(req, "w") as f:
        f.write("\n".join(lines) + "\n")
    if py:
        p = os.path.join(space, "Dockerfile")
        with open(p) as f:
            s = f.read()
        with open(p, "w") as f:
            f.write(re.sub(r"ARG PYTHON_VERSION=[\d.]+", f"ARG PYTHON_VERSION={py}", s))
    return clean, py


def bench_rows(meta):
    rows = []
    b = (meta.get("benchmark") or {}).get("datasets") or {}
    for d in ordered_datasets(meta["datasets"]):
        s = b.get(d)
        name = DATASET_INFO.get(d, {}).get("source", d)
        if s:
            rows.append(f"| {name} | {s['overall']:.1f} | {s['yesno']:.1f} | {s['open']:.1f} | {s['n']} |")
        else:
            rows.append(f"| {name} | – | – | – | – |")
    return rows


def model_card(repo_id, space_id, metas, default):
    front = ["---", "tags:", "- medical", "- visual-question-answering", "- pytorch", "- safetensors",
             "pipeline_tag: visual-question-answering", "datasets:"] + [f"- {d}" for d in DATASETS_ON_HUB] + ["---", ""]
    m0 = metas[default]
    lines = [f"# {m0.get('label') or 'MedCoFuse-VQA'}", "",
             "Medical visual question answering: ask a question about a radiology or pathology image and get an answer, "
             "with heat maps of the image regions the answer came from. Research prototype; not a medical device.", ""]
    lines += ["## Use it", ""]
    if space_id:
        lines += [f"- **Website:** https://huggingface.co/spaces/{space_id} (nothing to install).",
                  f"- **On your computer:** `git clone https://huggingface.co/spaces/{space_id}`, then "
                  "`pip install -r requirements.txt` and `python server.py --open`. The app downloads this model on "
                  "its first start. A `docker run` command is in the Space's menu (*Run locally*).", ""]
    else:
        lines += [f"Run the MedCoFuse-VQA web app with `python server.py --hub {repo_id} --open`.", ""]
    lines += ["## Test accuracy", "",
              "Measured by the web app's own code on each benchmark's full test split (%; canonical answer matching, "
              "e.g. *x-ray* = *xray*).", ""]
    for bid, m in metas.items():
        lines += [f"**{m.get('label') or bid}** (`{bid}/`)", "", "| Benchmark | Overall | Yes/no | Open | Questions |",
                  "|---|---:|---:|---:|---:|"] + bench_rows(m) + [""]
    lines += ["## Model", "",
              "- Two ImageNet-pretrained backbones from timm (ConvNeXt-S and EfficientNetV2-S) and a BERT-base question "
              "encoder; a question-routed multi-scale resampler, co-attention fusion and an answer classifier over the "
              "answers seen in training.",
              "- Each backbone is a separate network; per benchmark, the app averages them with ensemble weights "
              "chosen on validation data (see each `bundle.json`).",
              "- Trained on SLAKE, VQA-RAD and PathVQA (English), after image–caption pretraining on ROCOv2. "
              "No medical foundation model is involved.", "",
              "## Limits", "",
              "- Answers are chosen from the training answers; anything else cannot be predicted.",
              "- On VQA-RAD the answer often comes from the wording of the question more than from the image. The app's "
              "*image reliance* check shows this for each question.",
              "- Heat maps show which image regions the model used, not where a finding is.",
              "- Not for diagnosis or treatment decisions.", "",
              "## Files", "",
              "One folder per model version: `bundle.json` (predictors, ensemble weights, preprocessing settings), "
              "`weights/*.safetensors` (float16 weights), `answers.json` (answer vocabulary), `text_encoder/` "
              "(tokenizer), `samples/` (test-set images with questions the model answers correctly) and `SAMPLES.md` "
              "(the same as a demo script).", "",
              "The sample images come from the SLAKE, VQA-RAD and PathVQA test splits; their licences apply.", ""]
    return "\n".join(front + lines)


def space_readme(repo_id, space_id, meta):
    label = meta.get("label") or "MedCoFuse-VQA"
    front = ["---", "title: MedCoFuse VQA", "emoji: 🩻", "colorFrom: gray", "colorTo: blue", "sdk: docker",
             "app_port: 7860", "pinned: false", "short_description: Ask questions about radiology and pathology images",
             "models:", f"- {repo_id}", "---", ""]
    body = f"""# MedCoFuse VQA

Upload a radiology or pathology image, ask a question about it, and see the answer together with heat maps of where
it came from, what each of the two networks answered, and whether the answer depended on the image at all.

Model: [{label}](https://huggingface.co/{repo_id}). Research prototype: not a medical device, not for diagnosis.
Uploaded images are kept in memory only and never saved; still, don't upload images that identify a patient.

## Run it on your own computer

The app downloads the model (about 1–2 GB) from [{repo_id}](https://huggingface.co/{repo_id}) on its first start.

**With Python 3.10 or newer**

```bash
git clone https://huggingface.co/spaces/{space_id} medcofuse-vqa
cd medcofuse-vqa
pip install -r requirements.txt
python server.py --open          # http://127.0.0.1:8000
```

If the model doesn't load because of a library version, install the exact versions it was built with:
`pip install -r deploy/torch.txt -r deploy/requirements.txt` (add `--index-url https://download.pytorch.org/whl/cpu`
for the first file on Linux to get the smaller CPU build).

**With Docker**

```bash
docker run -p 7860:7860 registry.hf.space/{space_host(space_id).split(".")[0]}:latest   # http://localhost:7860
```

The Space's menu (⋮ → *Run locally*) shows the same command.

Everything else, including how the heat maps and the image reliance check work, is in [DOCS.md](DOCS.md).
"""
    return "\n".join(front) + body


def app_config(repo_id, sha, default):
    return {"about": "Where this copy of the app downloads its model from (written by tools/publish.py). "
                     "server.py reads it; --hub / --model / --offline override it.",
            "hub": repo_id, "revision": sha, "default_model": default, "bundles": [default]}


def stage_space(space, repo_id, space_id, sha, default, meta):
    if os.path.isdir(space):
        shutil.rmtree(space)
    os.makedirs(space)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".hub-manifest.json")
    for f in SPACE_FILES:
        shutil.copyfile(os.path.join(ROOT, f), os.path.join(space, f))
    for d in SPACE_DIRS:
        shutil.copytree(os.path.join(ROOT, d), os.path.join(space, d), ignore=ignore)
    shutil.copyfile(os.path.join(ROOT, "README.md"), os.path.join(space, "DOCS.md"))
    with open(os.path.join(space, "README.md"), "w", encoding="utf-8") as f:
        f.write(space_readme(repo_id, space_id, meta))
    with open(os.path.join(space, "app.json"), "w") as f:
        json.dump(app_config(repo_id, sha, default), f, indent=1)
    return write_deploy(space, meta)


# --- main --------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundles", nargs="+", help="bundle folders built by tools/build_bundle.py, e.g. models/v4")
    ap.add_argument("--repo", required=True, help="model repository: name (under your account) or user/name")
    ap.add_argument("--space", default=None, help="Space for the website: name or user/name (omit: weights only)")
    ap.add_argument("--default", default=None, help="bundle the website and app.json use (default: the last one given)")
    ap.add_argument("--datasets", nargs="*", default=None, help="publish only these predictors (default: all)")
    ap.add_argument("--private", action="store_true", help="private model repository (the Space then needs a token)")
    ap.add_argument("--private-space", action="store_true", help="private Space (only you can open the website)")
    ap.add_argument("--staging", default=os.path.join(tempfile.gettempdir(), "medvqa_publish"),
                    help="local folder for the converted files (not on Drive: about 1-2 GB per bundle)")
    ap.add_argument("--skip-check", action="store_true", help="don't re-ask the sample questions before uploading")
    ap.add_argument("--dry-run", action="store_true", help="prepare and check everything, upload nothing")
    args = ap.parse_args()

    ids = []
    for p in args.bundles:
        bid = os.path.basename(os.path.normpath(p))
        if not os.path.isfile(os.path.join(p, BUNDLE_FILE)):
            sys.exit(f"{p} is not a bundle (no {BUNDLE_FILE}). Build it with tools/build_bundle.py first.")
        if bid in ids:
            sys.exit(f"Two bundles named '{bid}'.")
        ids.append(bid)
    default = args.default or ids[-1]
    if default not in ids:
        sys.exit(f"--default {default} is not one of {ids}")

    api, user = None, "<your-username>"
    if not args.dry_run:
        try:
            from huggingface_hub import HfApi
        except ImportError:
            sys.exit("pip install huggingface_hub")
        api = HfApi()
        try:
            user = api.whoami()["name"]
        except Exception as e:
            sys.exit(f"No usable Hugging Face token ({type(e).__name__}: {e}).\nCreate one with write permission at "
                     "https://huggingface.co/settings/tokens and put it in HF_TOKEN (on Colab: a secret named HF_TOKEN).")
    repo_id = qualify(args.repo, user)
    space_id = qualify(args.space, user) if args.space else None

    model_stage = os.path.join(args.staging, "model")
    metas = {}
    for p, bid in zip(args.bundles, ids):
        log(f"[1/4] {bid}: self-contained copy with .safetensors weights -> {model_stage}/{bid}")
        metas[bid] = make_portable(p, os.path.join(model_stage, bid), args.datasets, log=log)
    with open(os.path.join(model_stage, "README.md"), "w", encoding="utf-8") as f:
        f.write(model_card(repo_id, space_id, metas, default))

    if not args.skip_check:
        log("[2/4] loading the converted bundles and re-asking their sample questions")
        for bid in ids:
            verify_bundle(model_stage, bid)

    sha = "<commit>"
    if api is not None:
        log(f"[3/4] uploading to https://huggingface.co/{repo_id} (only changed files are sent)")
        api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)
        info = api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=model_stage,
                                 allow_patterns=[f"{b}/*" for b in ids] + ["README.md"],
                                 delete_patterns=[f"{b}/*" for b in ids],
                                 commit_message=f"Publish {', '.join(ids)}")
        sha = getattr(info, "oid", None) or api.repo_info(repo_id).sha
    else:
        log(f"[3/4] dry run: would upload {model_stage} ({', '.join(ids)} + README.md) to {repo_id}")

    if space_id:
        space = os.path.join(args.staging, "space")
        clean, py = stage_space(space, repo_id, space_id, sha, default, metas[default])
        log(f"[4/4] Space files in {space}: Python {py or '(Dockerfile default)'}, "
            + (", ".join(f"{k} {v}" for k, v in clean.items()) or "library versions: deploy/ defaults"))
        if api is not None:
            api.create_repo(space_id, repo_type="space", space_sdk="docker", private=args.private_space, exist_ok=True)
            api.upload_folder(repo_id=space_id, repo_type="space", folder_path=space,
                              delete_patterns=[f"{d}/*" for d in SPACE_DIRS], commit_message=f"App for {repo_id}@{sha[:10]}")
    else:
        log("[4/4] no --space: website not updated")

    if api is not None:
        with open(os.path.join(ROOT, "app.json"), "w") as f:
            json.dump(app_config(repo_id, sha, default), f, indent=1)
        log(f"\nModel:   https://huggingface.co/{repo_id}  (revision {sha[:10]})")
        if space_id:
            log(f"Website: https://huggingface.co/spaces/{space_id}\n"
                f"         https://{space_host(space_id)}  (the app alone; add ?case=1&q=1 for a demo link)\n"
                "         The Space builds for about 5-10 minutes after each upload; its page shows the progress.")
        if args.private:
            log("\nThe model repository is private: in the Space's Settings, add a secret named HF_TOKEN holding a "
                "read-only token, or the website cannot download the model.")
        log(f"{os.path.join(ROOT, 'app.json')} now points at {repo_id}: a copy of this folder downloads the model itself.")


if __name__ == "__main__":
    main()
