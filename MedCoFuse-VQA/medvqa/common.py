"""Pieces shared by the real engine, the mock engine and the bundle builder. Standard library only."""
import json
import os
import re

BUNDLE_FILE = "bundle.json"
BUNDLE_FORMAT = "medcofuse-app-bundle/1"
YESNO = {"yes", "no"}

DATASET_INFO = {
    "slake": {"label": "Radiology", "detail": "SLAKE-trained checkpoint: CT, MRI and chest X-ray", "domain": "radiology",
              "source": "SLAKE"},
    "vqarad": {"label": "Radiology (VQA-RAD)", "detail": "VQA-RAD-trained checkpoint: clinician-written questions on CT, MRI and X-ray",
               "domain": "radiology", "source": "VQA-RAD"},
    "pathvqa": {"label": "Pathology", "detail": "PathVQA-trained checkpoint: microscopy and gross specimens",
                "domain": "pathology", "source": "PathVQA"},
}
DATASET_ORDER = ("slake", "vqarad", "pathvqa")      # how the UI lists them

SUGGESTED = {
    "radiology": ["What modality is used to take this image?", "Which part of the body does this image belong to?",
                  "What diseases are included in the picture?", "Is this image normal?", "Where is the abnormality?",
                  "In which plane is this image taken?"],
    # PathVQA's wording: the model names organs and systems well, and answers yes/no about a named finding well
    # (89% on the test set); it rarely names a diagnosis itself
    "pathology": ["Where is this from?", "What does this image show?", "Is carcinoma present?",
                  "Does this image show necrosis?", "Is inflammation present?"],
}


def backbone_label(name):
    base = name.split(".")[0]
    pretty = {"convnext_small": "ConvNeXt-S", "convnext_tiny": "ConvNeXt-T", "convnext_base": "ConvNeXt-B",
              "tf_efficientnetv2_s": "EfficientNetV2-S", "tf_efficientnetv2_m": "EfficientNetV2-M"}
    return pretty.get(base, base)


def dataset_info(d):
    return {"id": d, **DATASET_INFO.get(d, {"label": d, "detail": d, "domain": "radiology", "source": d})}


def ordered_datasets(ds):
    return sorted(ds, key=lambda d: (DATASET_ORDER.index(d) if d in DATASET_ORDER else 99, d))


# --- text: the notebooks' normalisation (cell 2) ---------------------------------------------------------------------
def norm_text(s):
    s = re.sub(r"\s+", " ", str(s).lower()).strip()
    return s.replace(" ?", "?")


def norm_answer(s):
    s = norm_text(s).strip(" .?!")
    return re.sub(r"\s*,\s*", ", ", s)


def model_question(q):
    """What the network is given for a typed question: the notebook's normalisation, plus a '?' when missing
    (almost every training question ends with one)."""
    q = norm_text(q)
    if q and q[-1] not in "?.!":
        q += "?"
    return q


_ARTICLE = re.compile(r"^(the|a|an)\s+")


def canon(a):
    """v4's canonical answer (evaluation only): "the right side" = "right", "x-ray" = "xray",
    "liver, heart" = "heart and liver"."""
    s = norm_answer(a)
    if s in YESNO:
        return s
    s = re.sub(r"[-_/]", " ", s)
    parts = []
    for p in re.split(r"\s*,\s*|\s+and\s+", s):
        p = _ARTICLE.sub("", re.sub(r"\s+", " ", p).strip())
        p = re.sub(r"\bx\s?rays?\b", "xray", p)
        p = re.sub(r"\s+(side|sided|scan)$", "", p)
        if p:
            parts.append(p)
    return ", ".join(sorted(set(parts))) if parts else s


def answers_match(pred, ref):
    return canon(pred) == canon(ref)


# --- bundles ---------------------------------------------------------------------------------------------------------
def find_bundles(models_dir):
    """Every sub-folder of models_dir with a bundle.json; the folder name is the bundle's id."""
    out = []
    if not models_dir or not os.path.isdir(models_dir):
        return out
    for entry in sorted(os.listdir(models_dir)):
        path = os.path.join(models_dir, entry)
        meta_path = os.path.join(path, BUNDLE_FILE)
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError) as e:
            out.append({"id": entry, "label": entry, "path": path, "error": f"unreadable bundle.json: {e}"})
            continue
        out.append({"id": entry, "label": meta.get("label") or entry, "path": path,
                    "datasets": ordered_datasets(meta.get("datasets", {})), "created": meta.get("created")})
    return out


def read_samples(bundle_path):
    """samples/samples.json of a bundle (written by tools/build_bundle.py), with absolute image paths."""
    p = os.path.join(bundle_path, "samples", "samples.json")
    if not os.path.isfile(p):
        return []
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("cases", data) if isinstance(data, dict) else data
    out = []
    for c in cases:
        f_abs = os.path.join(bundle_path, "samples", c["file"])
        if os.path.isfile(f_abs):
            out.append({**c, "path": f_abs})
    return out
