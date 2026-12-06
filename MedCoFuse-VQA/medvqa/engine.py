"""Inference engine of the web app: loads a model bundle, prepares images exactly like the notebooks, answers questions
with the per-dataset ensemble (checkpoint, TTA and ensemble weights as chosen on validation in the notebook) and
computes two heat maps:

* attention: the notebook's question-conditioned relevance (explain=True): the answer pooling's attention over the
  64 visual latents, traced through the resampler's cross-attention to image locations, mixed by the scale gate;
* Grad-CAM: on the backbone feature maps the fusion layers read (stride 16 and 32), for the log-probability of the
  final answer, mixed by the same scale gate.

The prediction logic (infer_batch / combine / decide) is the notebook's, line for line.
"""
import gc
import hashlib
import io
import json
import os
import re
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .common import (BUNDLE_FILE, DATASET_INFO, SUGGESTED, YESNO, answers_match, backbone_label, dataset_info,
                     find_bundles, model_question, ordered_datasets, read_samples)
from .model import ARCH_FIELDS, MedCoFuseV3

Image.MAX_IMAGE_PIXELS = 120_000_000          # refuse decompression bombs, allow large pathology scans
DISPLAY_MAX = 1280                             # longest side of the picture shown in the browser
ALLOWED_MISSING = ("position_ids", "token_type_ids")


class EngineError(Exception):
    """A problem the user can act on (shown in the UI as is)."""


# --- images: the notebooks' preprocessing ---------------------------------------------------------------------------
def trim_uniform_borders(img, tol=6.0, min_keep=0.5):
    """Notebook cell 2, returning the kept box as well."""
    a = np.asarray(img.convert("L"), dtype=np.float32)
    rows, cols = np.flatnonzero(a.std(1) > tol), np.flatnonzero(a.std(0) > tol)
    full = (0, 0, img.width, img.height)
    if len(rows) == 0 or len(cols) == 0:
        return img, full
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    if (y1 - y0) < min_keep * a.shape[0] or (x1 - x0) < min_keep * a.shape[1]:
        return img, full
    return img.crop((x0, y0, x1, y1)), (x0, y0, x1, y1)


def _decode_dicom(raw):
    try:
        import pydicom
    except ImportError:
        raise EngineError("This looks like a DICOM file. Install pydicom (pip install pydicom) to open it, "
                          "or export the image as PNG/JPEG.")
    ds = pydicom.dcmread(io.BytesIO(raw))
    try:
        a = ds.pixel_array
    except Exception as e:   # compressed transfer syntax without its decoder, etc.
        raise EngineError(f"Could not decode the DICOM pixel data ({e}). Export the image as PNG/JPEG instead.")
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    colour = photometric.startswith(("RGB", "YBR"))
    if a.ndim == 4 or (a.ndim == 3 and not colour):
        a = a[a.shape[0] // 2]                    # a volume / multi-frame file: its middle frame
    if a.ndim == 3:
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB")
    a = a.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)

    def first(v):
        return float(v[0]) if (v is not None and hasattr(v, "__len__") and not isinstance(v, str)) else (None if v is None else float(v))
    wc, ww = first(getattr(ds, "WindowCenter", None)), first(getattr(ds, "WindowWidth", None))
    if wc is not None and ww:
        lo, hi = wc - ww / 2, wc + ww / 2
    else:
        lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / max(float(hi - lo), 1e-6), 0, 1) * 255
    if photometric == "MONOCHROME1":
        a = 255 - a
    return Image.fromarray(a.astype(np.uint8), "L")


def decode_image(raw):
    if len(raw) > 132 and raw[128:132] == b"DICM":
        return _decode_dicom(raw)
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Image.DecompressionBombError:
        raise EngineError("The image is too large (more than 120 megapixels).")
    except Exception:
        raise EngineError("Could not read this file as an image. Use PNG, JPEG, TIFF, BMP, WebP or DICOM.")
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    return img


def to_rgb8(img):
    """The first lines of the notebook's letterbox: 16-bit / float images rescaled to 0-255, then RGB."""
    if img.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        a = np.asarray(img, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255
        img = Image.fromarray(a.astype(np.uint8))
    return img.convert("RGB")


class PreparedImage:
    """One uploaded image: the network input (exactly as in the notebooks) + what the browser needs to overlay maps."""

    def __init__(self, raw, name, cache_px, img_size, trim):
        self.key = hashlib.md5(raw).hexdigest()
        self.name = name or "image"
        src = decode_image(raw)
        self.grayscale = src.mode in ("1", "L", "LA", "I", "I;16", "I;16B", "I;16L", "F")
        rgb = to_rgb8(src)
        W, H = rgb.size
        cropped, box = trim_uniform_borders(rgb) if trim else (rgb, (0, 0, W, H))
        square = ImageOps.pad(cropped, (cache_px, cache_px), method=Image.Resampling.BICUBIC, color=(0, 0, 0))
        arr = np.asarray(square, dtype=np.uint8)
        # the notebook's eval_tf: Resize((img_size, img_size), antialias=True) + ToDtype(float32, scale=True)
        self.pixels = _eval_tf(img_size)(torch.from_numpy(arr.copy()).permute(2, 0, 1)).unsqueeze(0)
        self.square = square
        # where the square network input lies on the original picture (for drawing the maps on it), as fractions
        cw, ch = cropped.size
        if cw == ch:
            rw = rh = cache_px
        elif cw > ch:
            rw, rh = cache_px, round(ch / cw * cache_px)
        else:
            rw, rh = round(cw / ch * cache_px), cache_px
        ox, oy = round((cache_px - rw) * 0.5), round((cache_px - rh) * 0.5)
        sx, sy = rw / cw, rh / ch
        left, top = box[0] - ox / sx, box[1] - oy / sy
        self.overlay_box = [left / W, top / H, cache_px / sx / W, cache_px / sy / H]
        self.content_box = [box[0] / W, box[1] / H, cw / W, ch / H]
        self.size = (W, H)
        disp = rgb.convert("L") if self.grayscale else rgb
        if max(W, H) > DISPLAY_MAX:
            disp = disp.copy()
            disp.thumbnail((DISPLAY_MAX, DISPLAY_MAX), Image.Resampling.LANCZOS)
        self.display = disp
        self._png = {}

    def png(self, which):
        if which not in self._png:
            buf = io.BytesIO()
            (self.display if which == "display" else self.square).save(buf, format="PNG", optimize=False)
            self._png[which] = buf.getvalue()
        return self._png[which]

    def meta(self):
        return {"image_id": self.key, "name": self.name, "width": self.size[0], "height": self.size[1],
                "overlay_box": self.overlay_box, "content_box": self.content_box}


_TF = {}


def _eval_tf(size):
    if size not in _TF:
        import torchvision.transforms.v2 as T
        _TF[size] = T.Compose([T.Resize((size, size), antialias=True), T.ToDtype(torch.float32, scale=True)])
    return _TF[size]


def tta_views(px):
    """The notebook's TTA: the image and a 5 % centre zoom."""
    s = px.shape[-1]
    m = max(1, int(round(s * 0.05)))
    zoom = F.interpolate(px[..., m:s - m, m:s - m], size=(s, s), mode="bilinear", align_corners=False)
    return [px, zoom]


# --- the notebook's ensemble logic ------------------------------------------------------------------------------------
def combine(variants, weights, open_np):
    """Weighted average of several models' log-probabilities and router probabilities (notebook cell 10)."""
    pairs = [(v, float(w)) for v, w in zip(variants, weights) if w > 0]
    tot = sum(w for _, w in pairs)
    out = {k: sum(w * v[k].astype(np.float32) for v, w in pairs) / tot for k in ("p_closed", "lp_yn", "lp_open", "gate")}
    if len(pairs) > 1:   # an average of log-probabilities no longer sums to 1: renormalise over the open answers
        lo = out["lp_open"][:, open_np]
        mx = lo.max(1, keepdims=True)
        out["lp_open"] = out["lp_open"] - (mx + np.log(np.exp(lo - mx).sum(1, keepdims=True)))
    return out


def choice_ids(q, ans_words, open_np):
    """v5 choice decoding (v5 notebook, cell 10): for "is it A or B?" the open answer classes written right next to
    an "or" in the question; None unless at least two are found."""
    if " or " not in f" {q} ":
        return None
    qq = " " + " ".join(re.findall(r"[a-z0-9]+|,", q)).replace(" ,", " or") + " "     # "a, b, or c" -> "a or b or or c"
    ids = [k for k, a in enumerate(ans_words) if open_np[k] and a and (f" {a} or " in qq or f" or {a} " in qq)]
    return np.array(ids) if len(ids) >= 2 else None


def decide(var, answers_arr, choices=None):
    """Route with the router, then take the best answer of that branch (notebook cell 10). Also returns the
    renormalised yes/no probabilities and the top-5 open answers with probabilities.
    choices (v5 bundles only): per row None or the answer classes named as options in the question; such a row is
    answered with the best of its options and treated as open (the v5 notebook's decide)."""
    lp_open = var["lp_open"].astype(np.float32)
    N = len(lp_open)
    k = min(5, lp_open.shape[1] - 1)
    part = np.argpartition(-lp_open, k, axis=1)[:, :k]
    top5 = np.take_along_axis(part, np.argsort(-np.take_along_axis(lp_open, part, 1), 1), 1)
    open_pred = answers_arr[top5[:, 0]].copy()
    open_conf = np.exp(lp_open[np.arange(N), top5[:, 0]])
    yn = var["lp_yn"].astype(np.float64)
    yn = yn - np.logaddexp(yn[:, :1], yn[:, 1:2])
    closed_pred = np.where(yn[:, 0] >= yn[:, 1], "yes", "no").astype(object)
    closed = var["p_closed"] > 0.5
    if choices is not None:
        closed = closed.copy()
        for i, c in enumerate(choices):
            if c is not None:
                lo = lp_open[i, c].astype(np.float64)
                j = int(np.argmax(lo))
                open_pred[i] = answers_arr[c[j]]
                open_conf[i] = float(np.exp(lo[j] - np.logaddexp.reduce(lo)))
                closed[i] = False
    pred = np.where(closed, closed_pred, open_pred)
    conf = np.where(closed, np.exp(yn.max(1)), open_conf)
    top5_p = np.exp(np.take_along_axis(lp_open, top5, 1))
    return pred, conf, closed, np.exp(yn), top5, top5_p


def _norm01(m):
    m = m.astype(np.float32)
    lo, hi = float(m.min()), float(m.max())
    return (m - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(m)


def _resize_map(m, hw):
    if m.shape == tuple(hw):
        return m
    t = torch.from_numpy(m)[None, None]
    return F.interpolate(t, size=tuple(hw), mode="bilinear", align_corners=False)[0, 0].numpy()


def _nchw(f, c):
    return f.permute(0, 3, 1, 2) if (f.shape[1] != c and f.shape[-1] == c) else f


def cpu_threads():
    """CPUs this process may use: MEDVQA_THREADS, else the container's CPU quota (a Hugging Face Space or a Docker
    container sees every core of the host but may only use a few; too many threads then slow PyTorch down)."""
    if os.environ.get("MEDVQA_THREADS", "").isdigit():
        return max(1, int(os.environ["MEDVQA_THREADS"]))
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    quota = None
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:                       # cgroup v2
            q, p = f.read().split()[:2]
        quota = None if q == "max" else int(q) / int(p)
    except (OSError, ValueError):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f1, open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f2:
                q, p = int(f1.read()), int(f2.read())
            quota = q / p if q > 0 else None
        except (OSError, ValueError):
            pass
    if quota:
        n = min(n, max(1, int(quota + 0.5)))
    return n


class Engine:
    """Thread-safe: every public method takes the lock (one inference at a time)."""

    def __init__(self, models_dir, device="auto", amp=True, feature_cache=128, image_cache=64):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.amp_dtype = None
        if self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(self.device)[0] >= 8 else torch.float16
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            n = cpu_threads()
            if n < torch.get_num_threads():
                torch.set_num_threads(n)
        self.use_amp = amp
        self.models_dir = models_dir
        self.lock = threading.RLock()
        self.feature_cache, self.image_cache = feature_cache, image_cache
        self.state, self.message, self.bundle = "empty", "No model loaded", None
        self.models, self._arch_key, self._loaded = {}, None, {}
        self._feats, self._images, self._cf, self._pinned = OrderedDict(), OrderedDict(), {}, {}

    # --- bundles -------------------------------------------------------------------------------------------------
    def bundles(self):
        return find_bundles(self.models_dir)

    def load_bundle(self, bundle_id=None, path=None):
        """Load a bundle by id (folder name in models_dir) or by path. Builds the networks only when the architecture
        changes; switching between v3 and v4 bundles only swaps weights."""
        with self.lock:
            if path is None:
                found = {b["id"]: b for b in self.bundles()}
                if bundle_id not in found:
                    raise EngineError(f"No model bundle '{bundle_id}' in {self.models_dir}")
                path = found[bundle_id]["path"]
            self.state, self.message = "loading", f"Loading {os.path.basename(path)}"
            try:
                self._load(path, bundle_id or os.path.basename(os.path.normpath(path)))
            except Exception as e:
                self.state, self.message, self.bundle = "error", str(e), None
                raise
            self.state, self.message = "ready", "Ready"

    def _load(self, path, bundle_id):
        from transformers import AutoConfig, AutoTokenizer
        with open(os.path.join(path, BUNDLE_FILE), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(path, meta.get("answers_file", "answers.json")), encoding="utf-8") as f:
            answers = json.load(f)
        arch = meta["arch"]
        datasets = {}
        missing = []
        for d, spec in meta["datasets"].items():
            weights = [float(w) for w in spec["ensemble_weights"]]
            models = {}
            for bb, w in zip(meta["backbones"], weights):
                if w <= 0:                       # not part of this predictor's ensemble
                    continue
                m = spec["models"].get(bb)
                if m is None:
                    raise EngineError(f"bundle.json: no weights for {bb} in the {d} predictor")
                p = m["weights"] if os.path.isabs(m["weights"]) else os.path.normpath(os.path.join(path, m["weights"]))
                if not os.path.isfile(p):
                    missing.append(p)
                models[bb] = {"path": p, "use_tta": bool(m.get("use_tta", False))}
            datasets[d] = {"weights": weights, "models": models}
        if missing:
            raise EngineError("Checkpoint files not found:\n  " + "\n  ".join(sorted(set(missing)))
                              + "\nBuild the bundle with --portable, or keep it next to the notebook's Drive folders.")
        backbones = list(meta["backbones"])
        used = [bb for k, bb in enumerate(backbones) if any(s["weights"][k] > 0 for s in datasets.values())]
        text_dir = os.path.join(path, meta.get("text_encoder_dir", "text_encoder"))
        text_src = text_dir if os.path.isdir(text_dir) else arch["text_encoder"]
        tokenizer = AutoTokenizer.from_pretrained(text_src)
        text_config = AutoConfig.from_pretrained(text_src)
        n_ds = int(meta.get("n_dataset_tokens", len(meta["dataset_order"]) + 1))
        key = json.dumps([{k: arch[k] for k in ARCH_FIELDS}, len(answers), n_ds, used, text_config.to_dict()],
                         sort_keys=True, default=str)
        if key != self._arch_key:
            self.models.clear()
            self._arch_key = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            for bb in used:
                torch.manual_seed(0)
                m = MedCoFuseV3(bb, len(answers), n_ds, {k: arch[k] for k in ARCH_FIELDS}, text_config)
                m.backbone.to(memory_format=torch.channels_last)
                self.models[bb] = m.to(self.device).eval()
            self._arch_key = key
        self._loaded = {}
        self._feats.clear()
        self._pinned.clear()
        self._images.clear()
        self._cf.clear()
        self.tokenizer = tokenizer
        self.answers = answers
        self.answers_arr = np.array(answers, dtype=object)
        self.ans2id = {a: i for i, a in enumerate(answers)}
        if not YESNO <= set(self.ans2id):
            raise EngineError("The answer vocabulary has no 'yes'/'no'.")
        self.yes_id, self.no_id = self.ans2id["yes"], self.ans2id["no"]
        closed = torch.tensor([a in YESNO for a in answers])
        self.closed_vocab = closed.to(self.device)
        self.open_np = ~closed.numpy()
        self.choice_decoding = bool(meta.get("choice_decoding", False))       # v5 bundles
        self._ans_words = [" ".join(re.findall(r"[a-z0-9]+", a)) for a in answers]
        self.ds2id = {d: i for i, d in enumerate(meta["dataset_order"])}
        self.arch = arch
        self.bundle = {"id": bundle_id, "path": path, "meta": meta, "datasets": datasets, "backbones": backbones,
                       "used": used, "samples": read_samples(path)}
        # check every checkpoint now, so that a version problem shows up at start-up and not at the first question
        for d in ordered_datasets(datasets):
            for bb, m in datasets[d]["models"].items():
                if bb in self.models:
                    self._use(bb, m["path"])

    def _use(self, bb, path):
        """Load a checkpoint into backbone bb's network (if it isn't loaded already)."""
        model = self.models[bb]
        if self._loaded.get(bb) == path:
            return model
        if path.endswith(".safetensors"):                           # portable / downloaded bundles
            from safetensors.torch import load_file
            try:
                sd = load_file(path, device="cpu")
            except Exception as e:
                raise EngineError(f"Could not read {os.path.basename(path)} ({e}). The file may be incomplete: "
                                  "delete it and start the app again to download it anew.")
        else:                                                         # the notebooks' checkpoints
            try:
                sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            except (RuntimeError, TypeError, ValueError, OSError):  # old torch, or a filesystem without mmap
                sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = self._fit_answers(sd, path)
        try:
            res = model.load_state_dict(sd, strict=False)
        except RuntimeError as e:
            raise EngineError(f"{os.path.basename(path)} does not fit the network ({str(e)[:400]}). " + self._version_hint())
        bad_missing = [k for k in res.missing_keys if not k.endswith(ALLOWED_MISSING)]
        bad_unexp = [k for k in res.unexpected_keys if not (k.endswith(ALLOWED_MISSING) or k.startswith("text.pooler."))]
        if bad_missing or bad_unexp:
            raise EngineError(f"{os.path.basename(path)} does not fit the network: {len(bad_missing)} missing keys "
                              f"(e.g. {bad_missing[:3]}), {len(bad_unexp)} unexpected keys (e.g. {bad_unexp[:3]}). "
                              + self._version_hint())
        del sd
        self._loaded[bb] = path
        return model

    def _fit_answers(self, sd, path):
        """A checkpoint that knows fewer answers than the bundle's list: the v3 checkpoints (PathVQA, SLAKE) of a v7.1
        bundle, whose VQA-RAD model (Stage R, literature split) added answer classes at the end of the list. The added
        answers get a zero anchor and a bias of -1e4, so this checkpoint never predicts them and its own answers keep
        exactly their probabilities (exp(-1e4) is 0 in float32)."""
        n = len(self.answers)
        b = sd.get("ans_bias")
        if b is None or b.shape[0] == n:
            return sd
        if b.shape[0] > n:
            raise EngineError(f"{os.path.basename(path)} has {b.shape[0]} answer classes but the bundle's answer list "
                              f"only {n}: answers.json does not belong to this checkpoint.")
        sd = dict(sd)
        for k in ("ans_sem", "ans_free", "ans_bias"):
            t = sd[k]
            pad = torch.full((n - t.shape[0],) + tuple(t.shape[1:]), -1e4 if k == "ans_bias" else 0.0, dtype=t.dtype)
            sd[k] = torch.cat([t, pad])
        return sd

    def _version_hint(self):
        import timm
        import transformers
        built = (self.bundle or {}).get("meta", {}).get("versions") if self.bundle else None
        return (f"Installed: torch {torch.__version__}, timm {timm.__version__}, transformers {transformers.__version__}"
                + (f"; the bundle was built with {built}" if built else "")
                + ". Installing the bundle's timm/transformers versions usually fixes this.")

    # --- status ----------------------------------------------------------------------------------------------------
    def info(self):
        b = self.bundle
        out = {"state": self.state, "message": self.message, "device": self.device.type,
               "precision": (str(self.amp_dtype).replace("torch.", "") if (self.amp_dtype and self.use_amp) else "float32")}
        if b:
            meta = b["meta"]
            out["model"] = {
                "id": b["id"], "label": meta.get("label", b["id"]), "created": meta.get("created"),
                "notebook": meta.get("notebook"), "backbones": [backbone_label(x) for x in b["used"]],
                "datasets": [{**dataset_info(d), **({"detail": meta["datasets"][d]["detail"]}
                                                    if meta["datasets"].get(d, {}).get("detail") else {}), "ensemble": [
                    {"model": backbone_label(bb), "weight": w, "tta": b["datasets"][d]["models"][bb]["use_tta"]}
                    for bb, w in zip(b["backbones"], b["datasets"][d]["weights"]) if w > 0]}
                    for d in ordered_datasets(b["datasets"])],
                "benchmark": meta.get("benchmark"), "img_size": self.arch.get("img_size"),
                "n_answers": len(self.answers), "n_samples": len(b["samples"])}
        return out

    def suggestions(self):
        return SUGGESTED

    # --- images ----------------------------------------------------------------------------------------------------
    def prepare(self, raw, name="image"):
        """A PreparedImage, not stored (the builder uses this for test images)."""
        if self.bundle is None:
            raise EngineError("No model is loaded.")
        a = self.arch
        return PreparedImage(raw, name, int(a["cache_px"]), int(a["img_size"]), bool(a.get("trim_borders", True)))

    def add_image(self, raw, name="image"):
        with self.lock:
            img = self.prepare(raw, name)
            if img.key in self._images:
                self._images.move_to_end(img.key)
                return self._images[img.key].meta()
            self._images[img.key] = img
            while len(self._images) > self.image_cache:
                self._images.popitem(last=False)
            return img.meta()

    def image(self, image_id):
        img = self._images.get(image_id)
        if img is None:
            raise EngineError("This image is no longer in memory (the server restarted or the model changed). "
                              "Please upload it again.")
        return img

    def image_png(self, image_id, which):
        """(bytes, content type) of the picture shown in the browser ("display") or of the network input ("input").
        No lock: serving a picture must not wait for a running inference."""
        return self.image(image_id).png(which), "image/png"

    # --- inference -------------------------------------------------------------------------------------------------
    def _amp_on(self):
        return self.device.type == "cuda" and self.use_amp and self.amp_dtype is not None

    def _autocast(self):
        return torch.autocast("cuda", dtype=self.amp_dtype) if self._amp_on() else nullcontext()

    def _features(self, bb, img, view, pin=False):
        key = (self._loaded[bb], img.key, view, self._amp_on())
        f = self._pinned.get(key)
        if f is None:
            f = self._feats.get(key)
            if f is not None:
                self._feats.move_to_end(key)
        if f is None:
            px = img.pixels.to(self.device)
            if view == 1:
                px = tta_views(px)[1]
            with torch.no_grad(), self._autocast():
                f = [t.detach() for t in self.models[bb].backbone_features(px)]
            if not pin:
                self._feats[key] = f
                while len(self._feats) > self.feature_cache:
                    self._feats.popitem(last=False)
        if pin:
            self._pinned[key] = self._feats.pop(key, f)
        return f

    def warmup(self, stop=None):
        """Compute and keep the backbone features of the sample images, per predictor. Questions about a sample case
        and the image reliance check (which asks about the sample images) then skip the slow part, which matters on
        a CPU. Runs in the background and takes the lock for one image and network at a time, so questions asked
        meanwhile wait at most that long. Stops when another bundle is loaded."""
        b, t0, n = self.bundle, time.time(), 0
        if b is None or not b["samples"]:
            return 0
        for d in ordered_datasets(b["datasets"]):
            spec = b["datasets"][d]
            n_same = sum(s.get("dataset") == d for s in b["samples"])
            with self.lock:
                if self.bundle is not b:
                    return n
                imgs = self._counterfactuals(d, None, n=max(n_same + 1, 5))   # what image reliance draws from
            for img in imgs:
                for bb, m in spec["models"].items():
                    if (stop is not None and stop.is_set()) or self.bundle is not b:
                        return n
                    with self.lock:
                        if self.bundle is not b:
                            return n
                        self._use(bb, m["path"])
                        for v in ([0, 1] if m["use_tta"] else [0]):
                            self._features(bb, img, v, pin=True)
                    n += 1
        print(f"[warm-up] sample-image features ready ({n} image x network passes, {time.time() - t0:.0f} s)", flush=True)
        return n

    def _model_part(self, bb, img, q_ids, q_mask, ds, use_tta, explain=False, grad=False):
        """One network on one image (+ its TTA view): the notebook's infer_batch for one model."""
        model = self.models[bb]
        outs, leaves = [], None
        for v in ([0, 1] if use_tta else [0]):
            feats = self._features(bb, img, v)
            if v == 0 and grad:
                leaves = [f.detach().float().requires_grad_(True) for f in feats]
                with torch.enable_grad(), self._autocast():
                    o = model.forward_from_features(leaves, q_ids, q_mask, ds, explain=explain)
            else:
                with torch.no_grad(), self._autocast():
                    o = model.forward_from_features(feats, q_ids, q_mask, ds, explain=explain and v == 0)
            outs.append(o)
        with torch.no_grad():
            L = torch.stack([o["logits"].detach().float() for o in outs]).mean(0)
            TL = torch.stack([o["type_logit"].detach().float() for o in outs]).mean(0)
            G = torch.stack([o["gate"].detach().float() for o in outs]).mean(0)
            part = dict(p_closed=torch.sigmoid(TL).cpu().numpy(),
                        lp_yn=F.log_softmax(L[:, [self.yes_id, self.no_id]], -1).cpu().numpy(),
                        lp_open=F.log_softmax(L.masked_fill(self.closed_vocab, float("-inf")), -1)
                                 .clamp(min=-1e4).half().cpu().numpy(),
                        gate=G.cpu().numpy())
        return part, outs[0], leaves

    def _ensemble(self, img, questions, dataset, explain=False, grad=False):
        if self.bundle is None:
            raise EngineError("No model is loaded.")
        spec = self.bundle["datasets"].get(dataset)
        if spec is None:
            raise EngineError(f"This model has no '{dataset}' predictor.")
        enc = self.tokenizer(list(questions), padding="max_length", truncation=True, max_length=int(self.arch["max_q_len"]),
                             return_tensors="pt")
        q_ids, q_mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        ds = torch.full((len(questions),), self.ds2id[dataset], dtype=torch.long, device=self.device)
        members = []
        for bb, w in zip(self.bundle["backbones"], spec["weights"]):
            if w <= 0:
                continue
            m = spec["models"][bb]
            self._use(bb, m["path"])
            part, plain, leaves = self._model_part(bb, img, q_ids, q_mask, ds, m["use_tta"], explain, grad)
            members.append(dict(bb=bb, weight=w, tta=m["use_tta"], part=part, plain=plain, leaves=leaves))
        var = combine([m["part"] for m in members], [m["weight"] for m in members], self.open_np)
        return var, members

    def _choices(self, qs):
        if not (self.choice_decoding and qs):
            return None
        return [choice_ids(q, self._ans_words, self.open_np) for q in qs]

    def _decide(self, var, qs=None):
        return decide(var, self.answers_arr, self._choices(qs))

    def predict(self, img, questions, dataset, raw=False):
        """Batch prediction for one PreparedImage (no maps). raw=True passes the questions as they are (they are
        already normalised, e.g. benchmark questions); otherwise they get the UI's normalisation."""
        with self.lock:
            qs = list(questions) if raw else [model_question(q) for q in questions]
            var, members = self._ensemble(img, qs, dataset)
            pred, conf, closed, yn, top5, top5_p = self._decide(var, qs)
            out = []
            for i in range(len(qs)):
                per = []
                for m in members:
                    p1, c1, cl1, *_ = self._decide({k: v[i:i + 1] for k, v in m["part"].items()}, qs[i:i + 1])
                    per.append({"model": m["bb"], "answer": str(p1[0]), "confidence": float(c1[0])})
                out.append({"question": qs[i], "answer": str(pred[i]), "confidence": float(conf[i]),
                            "closed": bool(closed[i]), "p_closed": float(var["p_closed"][i]),
                            "p_yes": float(yn[i, 0]), "members": per})
            return out

    def ask(self, image_id, question, dataset, reference=None, maps=True):
        """One question about an uploaded image, with heat maps and the per-model breakdown."""
        with self.lock:
            t0 = time.time()
            img = self.image(image_id)
            q_in = (question or "").strip()
            if not q_in:
                raise EngineError("Type a question first.")
            if len(q_in) > 300:
                raise EngineError("Questions are limited to 300 characters.")
            q = model_question(q_in)
            var, members = self._ensemble(img, [q], dataset, explain=maps, grad=maps)
            pred, conf, closed, yn, top5, top5_p = self._decide(var, [q])
            answer, is_closed = str(pred[0]), bool(closed[0])
            choices = (self._choices([q]) or [None])[0]
            if is_closed:
                alts = [{"answer": "yes", "p": float(yn[0, 0])}, {"answer": "no", "p": float(yn[0, 1])}]
                alts.sort(key=lambda a: -a["p"])
            elif choices is not None:                  # v5 choice decoding: the options named in the question
                lo = var["lp_open"][0, choices].astype(np.float64)
                ps = np.exp(lo - np.logaddexp.reduce(lo))
                alts = sorted(({"answer": str(self.answers_arr[c]), "p": float(p)} for c, p in zip(choices, ps)),
                              key=lambda a: -a["p"])
            else:
                alts = [{"answer": str(self.answers_arr[j]), "p": float(p)} for j, p in zip(top5[0], top5_p[0])]
            res = {"question": q_in, "model_question": q, "dataset": dataset, "answer": answer,
                   "confidence": float(conf[0]), "kind": "closed" if is_closed else "open",
                   "p_closed": float(var["p_closed"][0]), "alternatives": alts,
                   "yes_no": {"yes": float(yn[0, 0]), "no": float(yn[0, 1])},
                   "choices": None if choices is None else [str(self.answers_arr[c]) for c in choices]}
            gate = var["gate"][0]
            res["scale"] = {"fine": float(gate[0]), "coarse": float(gate[1])} if len(gate) > 1 else None
            res["models"] = []
            for m in members:
                p1, c1, cl1, *_ = self._decide(m["part"], [q])
                res["models"].append({"id": m["bb"], "name": backbone_label(m["bb"]), "weight": m["weight"],
                                      "tta": m["tta"], "answer": str(p1[0]), "confidence": float(c1[0]),
                                      "agrees": str(p1[0]) == answer})
            if maps:
                res["heatmaps"] = self._maps(members, answer, is_closed)
            for m in members:                       # free the autograd graphs
                m["plain"] = m["leaves"] = None
            res["reference"] = reference or None
            res["reference_match"] = answers_match(answer, reference) if reference else None
            res["elapsed_ms"] = int(1000 * (time.time() - t0))
            return res

    def _maps(self, members, answer, is_closed):
        """Attention relevance and Grad-CAM per model + their weighted ensemble, on the fine (stride 16) grid."""
        att, cam, empty = {}, {}, {}
        grid = None
        for m in members:
            model, plain, leaves = self.models[m["bb"]], m["plain"], m["leaves"]
            H0, W0 = plain["grids"][0]
            grid = grid or (H0, W0)
            att[m["bb"]] = _resize_map(_norm01(plain["patch_relevance"][0].detach().float().view(H0, W0).cpu().numpy()), grid)
            with torch.enable_grad():
                L0 = plain["logits"].float()
                if is_closed:
                    target = F.log_softmax(L0[:, [self.yes_id, self.no_id]], -1)[0, 0 if answer == "yes" else 1]
                else:
                    target = F.log_softmax(L0.masked_fill(self.closed_vocab, float("-inf")), -1)[0, self.ans2id[answer]]
                if self._amp_on() and self.amp_dtype == torch.float16:
                    target = target * 1024.0       # keep float16 gradients clear of underflow (the map is normalised)
                grads = torch.autograd.grad(target, leaves, allow_unused=True)
            gate = plain["gate"][0].detach().float().cpu().numpy()
            total = np.zeros((H0, W0), np.float32)
            for s, (A, G) in enumerate(zip(leaves, grads)):
                if G is None:
                    continue
                c = model.scale_ch[s]
                A, G = _nchw(A.detach().float(), c), _nchw(G.detach().float(), c)
                w = G.mean((2, 3), keepdim=True)
                c_map = F.relu((w * A).sum(1))[0].cpu().numpy()
                if c_map.max() > 0:
                    total += gate[s] * _resize_map(c_map / c_map.max(), (H0, W0))
            empty[m["bb"]] = bool(total.max() <= 0)
            cam[m["bb"]] = _resize_map(_norm01(total), grid)
        ws = np.array([m["weight"] for m in members], np.float32)
        ws = ws / ws.sum()

        def mix(maps):
            return _norm01(sum(w * maps[m["bb"]] for w, m in zip(ws, members)))

        def pack(maps):
            out = {"ensemble": np.round(mix(maps), 3).ravel().tolist()} if len(members) > 1 else {}
            out.update({m["bb"]: np.round(maps[m["bb"]], 3).ravel().tolist() for m in members})
            if len(members) == 1:
                out["ensemble"] = out[members[0]["bb"]]
            return out

        return {"grid": list(grid), "attention": pack(att), "gradcam": pack(cam),
                "gradcam_empty": all(empty.values()),
                "sources": ([{"id": "ensemble", "name": "Ensemble"}] if len(members) > 1 else [])
                           + [{"id": m["bb"], "name": backbone_label(m["bb"])} for m in members]}

    # --- image reliance (the notebook's wrong-image test, for one question) ------------------------------------------
    def _counterfactuals(self, dataset, exclude_key, n=4):
        domain = DATASET_INFO.get(dataset, {}).get("domain")
        samples = self.bundle["samples"]
        same = [s for s in samples if s.get("dataset") == dataset]
        near = [s for s in samples if s.get("dataset") != dataset and DATASET_INFO.get(s.get("dataset"), {}).get("domain") == domain]
        out = []
        for s in same + near:
            if s["path"] not in self._cf:
                with open(s["path"], "rb") as f:
                    self._cf[s["path"]] = self.prepare(f.read(), os.path.basename(s["path"]))
            img = self._cf[s["path"]]
            if img.key != exclude_key and all(img.key != o.key for o in out):
                out.append(img)
            if len(out) >= n:
                break
        return out

    @staticmethod
    def _p_answer(var, i, answer, is_closed, ans2id, choices=None):
        if is_closed:
            yn = var["lp_yn"][i].astype(np.float64)
            yn = yn - np.logaddexp(yn[0], yn[1])
            return float(np.exp(yn[0 if answer == "yes" else 1]))
        if choices is not None:                  # v5 choice decoding: probability among the named options
            lo = var["lp_open"][i, choices].astype(np.float64)
            return float(np.exp(var["lp_open"][i, ans2id[answer]] - np.logaddexp.reduce(lo)))
        return float(np.exp(var["lp_open"][i, ans2id[answer]]))

    def reliance(self, image_id, question, dataset):
        """How much the answer depends on this image: the same question with unrelated images of the same domain."""
        with self.lock:
            img = self.image(image_id)
            q = model_question(question)
            var, _ = self._ensemble(img, [q], dataset)
            pred, conf, closed, *_ = self._decide(var, [q])
            answer, is_closed = str(pred[0]), bool(closed[0])
            choices = (self._choices([q]) or [None])[0]
            p_img = self._p_answer(var, 0, answer, is_closed, self.ans2id, choices)
            pool = self._counterfactuals(dataset, img.key)
            if len(pool) < 2:
                return {"available": False,
                        "reason": "Needs at least two sample images of this domain in the model bundle."}
            others = []
            for cf in pool:
                v2, _ = self._ensemble(cf, [q], dataset)
                p2, *_ = self._decide(v2, [q])
                others.append({"answer": str(p2[0]), "p_same": self._p_answer(v2, 0, answer, is_closed, self.ans2id, choices)})
            p_other = float(np.mean([o["p_same"] for o in others]))
            return {"available": True, "answer": answer, "p_image": p_img, "p_other": p_other, "delta": p_img - p_other,
                    "changed": sum(o["answer"] != answer for o in others), "n": len(others), "others": others}

    # --- samples ---------------------------------------------------------------------------------------------------
    def samples(self):
        return [] if self.bundle is None else self.bundle["samples"]
