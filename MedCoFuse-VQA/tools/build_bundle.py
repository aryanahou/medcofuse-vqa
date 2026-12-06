#!/usr/bin/env python3
"""Turn a MedCoFuse-VQA notebook export (v3-v7, cell 20) into a model bundle for the web app, check that the app
reproduces the notebook on the benchmarks' test splits, and pick demo cases that the app answers correctly.

v7.1 (MyDrive/medvqa_v7/export): the VQA-RAD predictor is the notebook's v7.1 "standard" Stage R model (fitted on
VQA-RAD's literature split, 70.1 % in cell 15c), read from the run records in MyDrive/medvqa_v7/runs; PathVQA and SLAKE
keep the export's classifier. --vqarad export keeps the export's (clean protocol) VQA-RAD model instead.

Run it in Colab on a GPU, with Google Drive mounted (see colab_launch.ipynb):

    python tools/build_bundle.py --export /content/drive/MyDrive/medvqa_v4/export \
                                 --out    /content/drive/MyDrive/medcofuse_app/models/v4 --label "MedCoFuse-VQA v4"

What it does
  1. bundle.json + answers.json + the BERT tokenizer/config, pointing at the notebook's checkpoints (relative paths;
     --portable copies the checkpoints into the bundle so the folder can be downloaded and run anywhere);
  2. loads the bundle with the app's own engine and answers every test question of every dataset in the export;
     compares accuracy and per-question predictions with the notebook's test_predictions.csv;
  3. picks sample cases (test images) whose questions the app answers correctly and confidently, saves the original
     image files, and re-checks every question from the saved file, in float16 and in float32 (the CPU's precision);
  4. measures each sample question's image reliance (same question, other images) and writes samples.json and
     SAMPLES.md, a demo script with the expected answers.
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from medvqa.common import (BUNDLE_FILE, BUNDLE_FORMAT, DATASET_INFO, YESNO, answers_match, norm_answer,  # noqa: E402
                           norm_text, ordered_datasets, read_samples)
from medvqa.model import ARCH_FIELDS                                                                         # noqa: E402

EXTRA_ARCH = ("img_size", "cache_px", "trim_borders", "max_q_len")
DEFAULT_CASES = {"slake": 6, "vqarad": 4, "pathvqa": 5}
MIN_CONF = {"closed": 0.80, "open": 0.55}

CATEGORIES = [
    ("modality", r"modality|what (kind|type) of (image|scan)|how was (this|the) image (taken|acquired)|imaging (technique|method)|\bct or mri\b|is this an? (ct|mri|x-?ray)"),
    ("plane", r"\bplane\b|\bview\b|orientation"),
    ("organ", r"\borgans?\b|part of the body|body part|which part|what part"),
    ("position", r"\bwhere\b|which side|\blocated|\blocation|\bleft\b|\bright\b|position|which lobe"),
    ("count", r"how many"),
    ("abnormality", r"abnormal|\bnormal\b|disease|lesion|tumou?r|mass|nodule|fracture|healthy|effusion|pneumo|cancer|edema|hemorrhage|infarct"),
    ("color", r"colou?r"),
    ("size", r"\bsize\b|largest|smallest|bigger|larger"),
    ("finding", r"what (does|is) (this|the) image show|what is present|what is shown|what is seen"),
]


def category(q):
    for name, pat in CATEGORIES:
        if re.search(pat, q):
            return name
    return "other"


def log(*a):
    print(*a, flush=True)


# --- 1. bundle files --------------------------------------------------------------------------------------------------
def find_rad_standard(exp, backbones):
    """v7.1: the Stage R runs of the "standard" protocol (VQA-RAD's literature split, fitted, best epoch on a validation
    set whose questions have their twins in training), from the notebook's run records <out_dir>/runs/rad_standard_*.pkl.
    v7's first, gently fine-tuned standard runs have no "best" checkpoint and are skipped; of several runs per backbone
    the newest wins. Returns ({backbone: {run, pkl, ckpt}}, backbones without one)."""
    import pickle
    root = os.path.dirname(os.path.abspath(exp))
    found = {}
    for p in sorted(glob.glob(os.path.join(root, "runs", "rad_standard_*.pkl")), key=os.path.getmtime):
        try:
            with open(p, "rb") as f:
                run = pickle.load(f)
        except Exception as e:
            log(f"  (could not read {os.path.basename(p)}: {e!r})")
            continue
        if (run.get("protocol") != "standard" or "best" not in (run.get("best_paths") or {})
                or run.get("name") not in backbones or "vqarad" not in run.get("results", {})):
            continue
        ck = run["results"]["vqarad"]["ckpt"]
        if not os.path.isfile(ck):
            alt = os.path.join(root, os.path.basename(ck))
            if not os.path.isfile(alt):
                log(f"  ({os.path.basename(p)}: its checkpoint {ck} is missing; skipped)")
                continue
            ck = alt
        found[run["name"]] = {"run": run, "pkl": p, "ckpt": ck}
    return found, [b for b in backbones if b not in found]


def notebook_rad_rows(exp, rad, backbones, weights, answers):
    """The notebook's own test predictions of the v7.1 standard VQA-RAD ensemble (cell 15c), rebuilt from the run
    records with the notebook's combine/decide, with each row's question and answer taken from test_predictions.csv
    (indexed by the notebook's row numbers)."""
    import numpy as np
    from medvqa.engine import combine, decide
    p = os.path.join(exp, "test_predictions.csv")
    if not os.path.isfile(p):
        return None
    Rs = [rad[bb]["run"]["results"]["vqarad"] for bb in backbones]
    rows = np.asarray(Rs[0]["test_rows"])
    if any(not np.array_equal(np.asarray(R["test_rows"]), rows) for R in Rs[1:]):
        log("  (the standard runs scored different test rows; no notebook comparison for VQA-RAD)")
        return None
    parts = []
    for R in Rs:
        t = dict(R["test"])
        if t["lp_open"].shape[1] != len(answers):
            log(f"  (a standard run has {t['lp_open'].shape[1]} answer classes, the bundle {len(answers)}; "
                "no notebook comparison for VQA-RAD)")
            return None
        t.setdefault("gate", np.zeros((len(rows), 2), np.float32))
        parts.append(t)
    var = combine(parts, weights, np.array([a not in YESNO for a in answers]))
    pred = decide(var, np.array(answers, dtype=object))[0]
    by_idx = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("dataset") == "vqarad":
                by_idx[str(r.get("") or r.get("Unnamed: 0") or "").strip()] = r
    out = []
    for i, a in zip(rows, pred):
        r = by_idx.get(str(int(i)))
        if r is None:
            log("  (test_predictions.csv does not list the standard runs' test rows; no notebook comparison for VQA-RAD)")
            return None
        out.append({"question": r["question"], "answer": r["answer"], "pred": str(a),
                    "correct": answers_match(str(a), r["answer"]), "correct_exact": str(a) == r["answer"]})
    return out


def write_bundle(args):
    exp = os.path.abspath(args.export)
    out = os.path.abspath(args.out)
    for f in ("predictors.json", "answers.json", "config.json"):
        if not os.path.isfile(os.path.join(exp, f)):
            sys.exit(f"{exp} has no {f}. Run the notebook's export cell (cell 20) first; it needs the earlier cells "
                     "(finished runs are reused from Drive, nothing retrains).")
    with open(os.path.join(exp, "predictors.json")) as f:
        pred = json.load(f)
    with open(os.path.join(exp, "config.json")) as f:
        cfg = json.load(f)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(exp, "answers.json"), encoding="utf-8") as f:
        answers = json.load(f)

    wanted = args.datasets or ordered_datasets(pred["datasets"])
    missing = [d for d in wanted if d not in pred["datasets"]]
    if missing:
        sys.exit(f"The export has no {missing}; it has {list(pred['datasets'])}")

    # v7.1: VQA-RAD from the standard-protocol Stage R runs
    rad, rad_info = None, None
    if "vqarad" in wanted and args.vqarad != "export":
        found, lacking = find_rad_standard(exp, pred["backbones"])
        if not lacking:
            rad = found
        elif args.vqarad == "standard":
            sys.exit(f"No finished v7.1 standard-protocol Stage R run for {lacking} in "
                     f"{os.path.join(os.path.dirname(exp), 'runs')} (rad_standard_*.pkl with a 'best' checkpoint). "
                     "Run MedCoFuse_VQA_v7_1.ipynb through cell 12b, or use --vqarad export.")
        elif found or int(pred.get("version", 0)) >= 7:
            log(f"  (no v7.1 standard-protocol run for {lacking}: VQA-RAD uses the export's model)")
    if rad:
        extras = [list(rad[bb]["run"].get("extra_answers") or []) for bb in pred["backbones"]]
        if any(e != extras[0] for e in extras[1:]):
            sys.exit("The standard runs of the two backbones added different answer classes; they can't be ensembled.")
        dup = set(answers) & set(extras[0])
        if dup:
            sys.exit(f"answers.json already holds the standard runs' added answers {sorted(dup)[:5]}: wrong export?")
        answers = answers + extras[0]
        w = ([float(x) for x in args.rad_weights.split(",")] if args.rad_weights
             else [1.0 / len(pred["backbones"])] * len(pred["backbones"]))
        if len(w) != len(pred["backbones"]) or sum(w) <= 0:
            sys.exit(f"--rad-weights needs {len(pred['backbones'])} weights, e.g. 0.5,0.5")
        rad_info = {"protocol": "standard (v7.1 Stage R, VQA-RAD's literature split)", "ensemble_weights": w,
                    "extra_answers": len(extras[0]),
                    "runs": {bb: os.path.basename(rad[bb]["pkl"]) for bb in pred["backbones"]},
                    "epochs": {bb: len(rad[bb]["run"].get("history") or []) for bb in pred["backbones"]}}
        log(f"  VQA-RAD: v7.1 standard Stage R models {[os.path.basename(rad[bb]['ckpt']) for bb in pred['backbones']]}, "
            f"ensemble weights {w}, +{len(extras[0])} answer classes ({len(answers)} in all)")
    with open(os.path.join(out, "answers.json"), "w", encoding="utf-8") as f:
        json.dump(answers, f)

    datasets, copied = {}, {}

    def place(src):
        if not args.portable:
            return os.path.relpath(src, out)
        if src not in copied:
            dst = os.path.join(out, "weights", os.path.basename(src))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not (os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                log(f"  copying {os.path.basename(src)} ({os.path.getsize(src) / 1e6:.0f} MB)")
                shutil.copyfile(src, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
            copied[src] = os.path.relpath(dst, out)
        return copied[src]

    for d in wanted:
        if d == "vqarad" and rad:
            R = {bb: rad[bb]["run"]["results"]["vqarad"] for bb in pred["backbones"]}
            datasets[d] = {"ensemble_weights": rad_info["ensemble_weights"],
                           "detail": "VQA-RAD-trained checkpoint: clinician-written questions on CT, MRI and X-ray",
                           "models": {bb: {"weights": place(os.path.normpath(rad[bb]["ckpt"])),
                                           "use_tta": bool(R[bb].get("use_tta", False))} for bb in pred["backbones"]}}
            continue
        spec = pred["datasets"][d]
        models = {}
        for bb, m in spec["models"].items():
            src = os.path.normpath(os.path.join(exp, m["weights"]))
            if not os.path.isfile(src):
                sys.exit(f"Checkpoint for {bb} / {d} not found: {src}")
            models[bb] = {"weights": place(src), "use_tta": bool(m.get("use_tta", False))}
        datasets[d] = {"ensemble_weights": [float(x) for x in spec["ensemble_weights"]], "models": models}

    arch = {k: cfg[k] for k in ARCH_FIELDS + EXTRA_ARCH}
    for k in ("img_size", "cache_px", "max_q_len"):
        arch[k] = int(arch[k])

    from transformers import AutoConfig, AutoTokenizer
    tdir = os.path.join(out, "text_encoder")
    AutoTokenizer.from_pretrained(cfg["text_encoder"]).save_pretrained(tdir)
    AutoConfig.from_pretrained(cfg["text_encoder"]).save_pretrained(tdir)

    import platform

    import timm
    import torch
    import torchvision
    import transformers
    nb = re.search(r"medvqa_(v\d+)", exp)
    nb_name = (f"MedCoFuse_VQA_{nb.group(1)}{'_1' if rad else ''}.ipynb") if nb else None
    meta = {"format": BUNDLE_FORMAT, "label": args.label or os.path.basename(out),
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "notebook": nb_name, "source_export": exp, "vqarad_model": rad_info,
            "backbones": pred["backbones"], "dataset_order": cfg["dataset_order"],
            "n_dataset_tokens": int(cfg.get("n_dataset_tokens", len(cfg["dataset_order"]) + 1)),
            "datasets": datasets, "arch": arch, "answers_file": "answers.json", "text_encoder_dir": "text_encoder",
            "answer_canon": bool(cfg.get("answer_canon", False)), "portable": bool(args.portable),
            "notebook_version": cfg.get("version"), "choice_decoding": bool(cfg.get("choice_decoding", False)),
            "facts_datasets_used": list(cfg.get("facts_datasets_used") or []),
            "notebook_writer": notebook_writer(exp),
            "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__, "timm": timm.__version__,
                         "transformers": transformers.__version__, "python": platform.python_version()}}
    save_meta(out, meta)
    log(f"bundle written to {out} ({'portable: checkpoints copied' if args.portable else 'checkpoints referenced in place'})")
    nb_rad = (notebook_rad_rows(exp, rad, pred["backbones"], rad_info["ensemble_weights"], answers) if rad else None)
    return out, meta, exp, nb_rad


def notebook_writer(exp):
    """v6: whether the notebook answered open questions with its answer writer (export/writer.json). The app uses
    the classifier only, which is the same network and checkpoints as v3-v5."""
    p = os.path.join(exp, "writer.json")
    if not os.path.isfile(p):
        return False
    try:
        with open(p) as f:
            return bool((json.load(f).get("decision") or {}).get("use_writer", False))
    except (OSError, ValueError):
        return False


def save_meta(out, meta):
    with open(os.path.join(out, BUNDLE_FILE + ".tmp"), "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(os.path.join(out, BUNDLE_FILE + ".tmp"), os.path.join(out, BUNDLE_FILE))


# --- 2. test data (the notebooks' loaders, test split only) ------------------------------------------------------------
def _raw_of(im):
    if isinstance(im, dict):
        if im.get("bytes"):
            return im["bytes"]
        with open(im["path"], "rb") as f:
            return f.read()
    buf = io.BytesIO()                       # a decoded PIL image (only if decode=False could not be applied)
    im.save(buf, format="PNG")
    return buf.getvalue()


def _hf_test_split(repo):
    from datasets import load_dataset
    try:
        from huggingface_hub import list_repo_files
        files = [f for f in list_repo_files(repo, repo_type="dataset")
                 if f.endswith(".parquet") and re.match(r"test[-_.]", f.split("/")[-1])]
        if files:
            ds = load_dataset("parquet", data_files={"test": [f"hf://datasets/{repo}/{f}" for f in files]}, split="test")
        else:
            ds = load_dataset(repo, split="test")
    except Exception as e:
        log(f"  (parquet shortcut failed: {e!r}; downloading the whole dataset)")
        ds = load_dataset(repo, split="test")
    try:
        from datasets import Image as HFImage
        ds = ds.cast_column("image", HFImage(decode=False))
    except Exception:
        pass
    return ds


def load_test(name):
    if os.environ.get("MEDVQA_TEST_ROWS"):          # tests only (tools/test_v7.py --keep): synthetic test splits
        import pickle
        with open(os.environ["MEDVQA_TEST_ROWS"], "rb") as f:
            return pickle.load(f)[name]
    rows = []
    if name in ("vqarad", "pathvqa"):
        repo = {"vqarad": "flaviagiammarino/vqa-rad", "pathvqa": "flaviagiammarino/path-vqa"}[name]
        for ex in _hf_test_split(repo):
            rows.append(dict(raw=_raw_of(ex["image"]), question=norm_text(ex["question"]), answer=norm_answer(ex["answer"]),
                             native_type=None, meta={}))
    elif name == "slake":
        from huggingface_hub import hf_hub_download
        repo = "BoKelvin/SLAKE"
        zpath = hf_hub_download(repo, "imgs.zip", repo_type="dataset")
        with open(hf_hub_download(repo, "test.json", repo_type="dataset"), encoding="utf-8") as f:
            items = [x for x in json.load(f) if x["q_lang"] == "en"]
        with zipfile.ZipFile(zpath) as zf:
            for x in items:
                rows.append(dict(raw=zf.read(f"imgs/{x['img_name']}"), question=norm_text(x["question"]),
                                 answer=norm_answer(x["answer"]), native_type=x["answer_type"].strip().lower(),
                                 meta={"modality": x.get("modality"), "location": x.get("location"),
                                       "img_name": x["img_name"]}))
    else:
        raise ValueError(name)
    # the notebook drops exact duplicates (same image content, question and answer)
    seen, out, raws = set(), [], {}
    for r in rows:
        r["md5"] = hashlib.md5(r["raw"]).hexdigest()
        r["raw"] = raws.setdefault(r["md5"], r["raw"])          # one copy of each image in memory
        k = (r["md5"], r["question"], r["answer"])
        if k not in seen:
            seen.add(k)
            r["is_closed"] = r["answer"] in YESNO
            r["bench_type"] = r["native_type"] or ("closed" if r["is_closed"] else "open")
            out.append(r)
    return out


# --- 3. evaluation -----------------------------------------------------------------------------------------------------
def evaluate(engine, name, rows, limit_images=0):
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["md5"]].append(r)
    keys = list(by_img)
    if limit_images:
        keys = keys[:limit_images]
    t0 = time.time()
    for k, key in enumerate(keys):
        group = by_img[key]
        img = engine.prepare(group[0]["raw"], key)
        res = engine.predict(img, [r["question"] for r in group], name, raw=True)
        for r, p in zip(group, res):
            r.update(pred=p["answer"], conf=p["confidence"], routed_closed=p["closed"],
                     correct=answers_match(p["answer"], r["answer"]), exact=p["answer"] == r["answer"])
        if (k + 1) % 100 == 0:
            log(f"  {name}: {k + 1}/{len(keys)} images, {time.time() - t0:.0f} s")
    return [r for key in keys for r in by_img[key]]


def summary(rows):
    def mean(xs):
        xs = list(xs)
        return 100.0 * sum(xs) / len(xs) if xs else float("nan")
    return {"n": len(rows), "overall": mean(r["correct"] for r in rows), "overall_exact": mean(r["exact"] for r in rows),
            "yesno": mean(r["correct"] for r in rows if r["is_closed"]),
            "open": mean(r["correct"] for r in rows if r["bench_type"] == "open"),
            "open_exact": mean(r["exact"] for r in rows if r["bench_type"] == "open")}


def compare_with_notebook(exp, name, rows, canonical, nb=None):
    """Accuracy of the notebook's own test predictions, and agreement on questions that occur once in both.
    nb: the notebook's predictions when they are not those of test_predictions.csv (v7.1's standard VQA-RAD model)."""
    if nb is None:
        p = os.path.join(exp, "test_predictions.csv")
        if not os.path.isfile(p):
            return None
        nb = []
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("dataset") == name:
                    nb.append(r)
    if not nb:
        return None
    truth = lambda v: v is True or str(v).strip().lower() in ("true", "1")
    col = "correct" if (canonical or "correct_exact" not in nb[0]) else "correct_exact"
    nb_acc = 100.0 * sum(truth(r[col]) for r in nb) / len(nb)
    key = lambda q, a: (q, a)
    c_nb = Counter(key(r["question"], r["answer"]) for r in nb)
    c_app = Counter(key(r["question"], r["answer"]) for r in rows)
    nb_pred = {key(r["question"], r["answer"]): r["pred"] for r in nb if c_nb[key(r["question"], r["answer"])] == 1}
    same = n = 0
    for r in rows:
        k = key(r["question"], r["answer"])
        if c_app[k] == 1 and k in nb_pred:
            n += 1
            same += nb_pred[k] == r["pred"]
    return {"notebook_overall": nb_acc, "notebook_n": len(nb), "agreement": 100.0 * same / n if n else None,
            "n_compared": n}


# --- 4. demo cases -------------------------------------------------------------------------------------------------------
def image_ext(raw):
    from PIL import Image
    fmt = (Image.open(io.BytesIO(raw)).format or "").upper()
    return {"JPEG": ".jpg", "PNG": ".png", "GIF": ".gif", "WEBP": ".webp"}.get(fmt)


def good(r):
    kind = "closed" if r["is_closed"] else "open"
    return r.get("correct") and r["conf"] >= MIN_CONF[kind] and r["routed_closed"] == r["is_closed"]


def pick_cases(rows, k, max_q):
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["md5"]].append(r)
    cands = []
    for key, group in by_img.items():
        ok = [r for r in group if good(r)]
        if not ok:
            continue
        n_open = sum(not r["is_closed"] for r in ok)
        cats = {category(r["question"]) for r in ok}
        score = 2.0 * min(n_open, 3) + min(len(ok), 4) + 0.5 * len(cats) + sum(r["conf"] for r in ok) / len(ok)
        style = (group[0]["meta"].get("modality"), group[0]["meta"].get("location"))
        cands.append((score, key, ok, style))
    cands.sort(key=lambda c: -c[0])
    chosen, used_style, used_open = [], Counter(), Counter()
    for score, key, ok, style in cands:
        if len(chosen) >= 3 * k:          # extra candidates, in case verification removes some
            break
        if style != (None, None) and used_style[style] >= 2:
            continue
        top_open = next((r["answer"] for r in sorted(ok, key=lambda r: -r["conf"]) if not r["is_closed"]), None)
        if top_open and used_open[top_open] >= 2:
            continue
        used_style[style] += 1
        if top_open:
            used_open[top_open] += 1
        chosen.append((key, select_questions(ok, max_q + 2)))
    return chosen


def select_questions(ok, n):
    """Open questions first, distinct categories, then a yes and a no if there are both."""
    ok = sorted(ok, key=lambda r: (r["is_closed"], -r["conf"]))
    out, cats = [], set()
    for r in ok:
        c = category(r["question"])
        if c not in cats and len(out) < n:
            out.append(r)
            cats.add(c)
    for ans in ("yes", "no"):
        if len(out) < n and not any(r["answer"] == ans for r in out):
            extra = next((r for r in ok if r["answer"] == ans and r not in out), None)
            if extra:
                out.append(extra)
    for r in ok:
        if len(out) >= n:
            break
        if r not in out:
            out.append(r)
    return out


def verify(engine, raw, name, questions, dataset, fp32):
    """Answer the questions from the saved file exactly as the web app does (UI normalisation); also in float32."""
    img = engine.prepare(raw, name)
    passes = {}
    for amp in ([True, False] if fp32 else [True]):
        engine.use_amp = amp and engine.device.type == "cuda"
        res = engine.predict(img, [r["question"] for r in questions], dataset)
        for r, p in zip(questions, res):
            ok = answers_match(p["answer"], r["answer"]) and p["closed"] == r["is_closed"]
            passes[id(r)] = passes.get(id(r), True) and ok
            if amp:
                r["ui_pred"], r["ui_conf"] = p["answer"], p["confidence"]
    engine.use_amp = True
    return [r for r in questions if passes[id(r)]]


def build_cases(engine, out, results, wanted, max_q, fp32):
    sdir = os.path.join(out, "samples")
    if os.path.isdir(sdir):
        shutil.rmtree(sdir)
    os.makedirs(sdir)
    cases = []
    for d in ordered_datasets(results):
        k = wanted.get(d, 0)
        if not k:
            continue
        info = DATASET_INFO.get(d, {"source": d})
        n_ok = 0
        for key, qs in pick_cases(results[d], k, max_q):
            if n_ok >= k:
                break
            raw = qs[0]["raw"]
            ext = image_ext(raw)
            if ext is None:                   # not a browser format: store as PNG and verify that file
                from PIL import Image
                buf = io.BytesIO()
                Image.open(io.BytesIO(raw)).save(buf, format="PNG")
                raw, ext = buf.getvalue(), ".png"
            cid = f"{d}-{n_ok + 1}"
            fname = cid + ext
            with open(os.path.join(sdir, fname), "wb") as f:
                f.write(raw)
            with open(os.path.join(sdir, fname), "rb") as f:
                raw2 = f.read()
            passed = verify(engine, raw2, fname, qs, d, fp32)
            if not passed:
                os.remove(os.path.join(sdir, fname))
                log(f"  {d}: a candidate failed re-verification from its file; skipped")
                continue
            n_ok += 1
            meta = {k2: v for k2, v in qs[0]["meta"].items() if v}
            cases.append({"id": cid, "file": fname, "dataset": d, "source": f"{info['source']} test set",
                          "title": f"{info['source']} case {n_ok}", "meta": meta, "md5": key,
                          "_rows": passed})
        log(f"  {d}: {n_ok} sample cases")
    return cases


def add_reliance(engine, out, cases, max_q):
    engine.bundle["samples"] = read_samples(out)
    for c in cases:
        with open(os.path.join(out, "samples", c["file"]), "rb") as f:
            image_id = engine.add_image(f.read(), c["file"])["image_id"]
        qs = []
        for r in c.pop("_rows"):
            rel = engine.reliance(image_id, r["question"], c["dataset"])
            q = {"question": r["question"], "answer": r["answer"], "predicted": r["ui_pred"],
                 "confidence": round(r["ui_conf"], 4), "kind": "closed" if r["is_closed"] else "open",
                 "category": category(r["question"]), "exact_match": r["ui_pred"] == r["answer"]}
            if rel.get("available"):
                q["reliance"] = {k: round(rel[k], 4) for k in ("p_image", "p_other", "delta")}
                q["reliance"].update(changed=rel["changed"], n=rel["n"])
            qs.append(q)
        # image-dependent questions first; a yes/no question the image barely affects is dropped if others remain
        delta = lambda q: q.get("reliance", {}).get("delta", 0.0)
        strong = [q for q in qs if not (q["kind"] == "closed" and delta(q) < 0.05)]
        qs = strong if strong else qs
        qs.sort(key=lambda q: (-delta(q), q["kind"] == "closed"))
        c["questions"] = qs[:max_q]
        c["subtitle"] = f"{len(c['questions'])} verified question{'s' if len(c['questions']) != 1 else ''}"
    return cases


def write_samples(out, cases, label):
    with open(os.path.join(out, "samples", "samples.json"), "w") as f:
        json.dump({"model": label, "built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   "cases": [{k: v for k, v in c.items() if not k.startswith("_")} for c in cases]}, f, indent=1)


def write_demo_script(out, cases, meta):
    L = [f"# Demo script: {meta['label']}", "",
         "Every question below was answered correctly by the web app's own code when this bundle was built, from the saved",
         "image file, in float16 (GPU) and float32 (CPU precision). Confidence is the app's; *image reliance* compares the",
         "answer's probability with this image against unrelated images of the same domain (large = the image mattered).",
         "", "Open a case directly with `http://<server>/?case=<case id>&q=<question number>`.", ""]
    for c in cases:
        L += [f"## {c['title']}  (`{c['id']}`, file `samples/{c['file']}`)", "",
              "| # | Question | Expected answer | App answer | Confidence | Image reliance |", "|---|---|---|---|---|---|"]
        for i, q in enumerate(c["questions"], 1):
            rel = q.get("reliance")
            rtxt = f"{100 * rel['p_image']:.0f}% vs {100 * rel['p_other']:.0f}% on other images" if rel else "n/a"
            L.append(f"| {i} | {q['question']} | {q['answer']} | {q['predicted']} | {100 * q['confidence']:.0f}% | {rtxt} |")
        L.append("")
    b = meta.get("benchmark", {}).get("datasets", {})
    if b:
        L += ["## Accuracy of this bundle on the full test splits (app code)", "",
              "| Dataset | n | Overall | Yes/no | Open | Notebook overall | Per-question agreement |", "|---|---|---|---|---|---|---|"]
        for d, s in b.items():
            nbo = f"{s['notebook_overall']:.2f}" if s.get("notebook_overall") is not None else "n/a"
            agr = f"{s['agreement']:.1f}% of {s['n_compared']}" if s.get("agreement") is not None else "n/a"
            L.append(f"| {d} | {s['n']} | {s['overall']:.2f} | {s['yesno']:.2f} | {s['open']:.2f} | {nbo} | {agr} |")
        L.append("")
    with open(os.path.join(out, "SAMPLES.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# --- main ------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="the notebook's export folder (MyDrive/medvqa_v4/export)")
    ap.add_argument("--out", required=True, help="bundle folder to create, e.g. <app>/models/v4")
    ap.add_argument("--label", default=None, help='name shown in the app, e.g. "MedCoFuse-VQA v4"')
    ap.add_argument("--portable", action="store_true", help="copy the checkpoints into the bundle (about 0.3-0.4 GB each)")
    ap.add_argument("--datasets", nargs="*", default=None, help="subset of the export's datasets (default: all)")
    ap.add_argument("--cases", default=",".join(f"{k}={v}" for k, v in DEFAULT_CASES.items()),
                    help="sample cases per dataset, e.g. slake=6,vqarad=4,pathvqa=5")
    ap.add_argument("--questions-per-case", type=int, default=4)
    ap.add_argument("--limit-images", type=int, default=0, help="evaluate only the first N test images per dataset (0 = all)")
    ap.add_argument("--no-fp32-check", action="store_true", help="skip re-checking the sample questions in float32")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--vqarad", choices=("auto", "standard", "export"), default="auto",
                    help="v7 exports: VQA-RAD from the v7.1 standard-protocol runs (auto: when they exist) or from the export")
    ap.add_argument("--rad-weights", default=None,
                    help="ensemble weights of the v7.1 standard VQA-RAD models, one per backbone (default: equal, "
                         "which is what the v7.1 notebook chose: cell 15c printed (0.5, 0.5))")
    args = ap.parse_args()

    out, meta, exp, nb_rad = write_bundle(args)
    from medvqa.engine import Engine
    engine = Engine(os.path.dirname(out), device=args.device)
    log(f"loading the bundle with the app's engine on {engine.device} ...")
    engine.load_bundle(path=out)

    canonical = meta["answer_canon"]
    results, bench = {}, {}
    for d in ordered_datasets(meta["datasets"]):
        log(f"{d}: downloading the test split ...")
        rows = load_test(d)
        log(f"{d}: {len(rows)} test questions on {len({r['md5'] for r in rows})} images; answering them with the app ...")
        rows = evaluate(engine, d, rows, args.limit_images)
        results[d] = rows
        s = summary(rows)
        cmp = (compare_with_notebook(exp, d, rows, canonical, nb_rad if d == "vqarad" else None)
               if not args.limit_images else None)
        if cmp:
            s.update(cmp)
        bench[d] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}

    log("\nTest accuracy with the web app's code (%):")
    log(f"{'dataset':10s} {'n':>6s} {'overall':>8s} {'exact':>8s} {'yes/no':>8s} {'open':>8s} {'notebook':>9s} {'agreement':>10s}")
    worst = []
    for d, s in bench.items():
        nb = s.get("notebook_overall")
        nb_cmp = s["overall"] if canonical else s["overall_exact"]
        nb_txt = "n/a" if nb is None else "%.2f" % nb
        agr_txt = "n/a" if s.get("agreement") is None else "%.1f%%" % s["agreement"]
        log(f"{d:10s} {s['n']:6d} {s['overall']:8.2f} {s['overall_exact']:8.2f} {s['yesno']:8.2f} {s['open']:8.2f} "
            f"{nb_txt:>9s} {agr_txt:>10s}")
        if d in meta["facts_datasets_used"]:
            log(f"{'':10s} ({d}: the notebook answered with same-image facts from training, the app doesn't, so a gap is expected)")
        elif meta.get("notebook_writer") and not (d == "vqarad" and meta.get("vqarad_model")):
            log(f"{'':10s} ({d}: the notebook's open answers come from its v6 answer writer, the app uses the classifier "
                "only, so open questions can differ; yes/no should match)")
        elif nb is not None and (abs(nb_cmp - nb) > 1.5 or (s.get("agreement") or 100) < 95):
            worst.append(d)
    if worst:
        log(f"\n!! WARNING: the app does not reproduce the notebook on {worst}. Check that the export belongs to the "
            "notebook run you meant, and that timm/transformers match the notebook's versions.")
    else:
        log("\nThe app reproduces the notebook's test results." if any(s.get("notebook_overall") is not None for s in bench.values())
            else "\n(only part of each test split was answered (--limit-images): no comparison with the notebook)"
            if args.limit_images else "\n(no test_predictions.csv in the export: nothing to compare with)")
    meta["benchmark"] = {"matching": "canonical", "datasets": bench,
                         "limit_images": args.limit_images}

    wanted = {}
    for part in args.cases.split(","):
        if "=" in part:
            k, v = part.split("=")
            wanted[k.strip()] = int(v)
    log("\nPicking and verifying sample cases ...")
    cases = build_cases(engine, out, results, wanted, args.questions_per_case, not args.no_fp32_check)
    write_samples(out, cases, meta["label"])          # reliance needs the sample images registered first
    cases = add_reliance(engine, out, cases, args.questions_per_case)
    write_samples(out, cases, meta["label"])
    meta["samples"] = {"cases": len(cases), "questions": sum(len(c["questions"]) for c in cases)}
    save_meta(out, meta)
    write_demo_script(out, cases, meta)
    log(f"\n{len(cases)} sample cases, {meta['samples']['questions']} verified questions -> {out}/samples")
    log(f"demo script with the expected answers: {out}/SAMPLES.md")


if __name__ == "__main__":
    main()
