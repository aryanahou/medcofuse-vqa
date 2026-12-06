"""A stand-in for the real engine with the same interface, standard library only.

`python server.py --mock` uses it to work on the interface without PyTorch or a checkpoint. Its answers and maps are
made up (the UI says so in a banner); never use it to demo the model.
"""
import hashlib
import json
import math
import os
import struct
import threading
import time

from .common import (BUNDLE_FILE, SUGGESTED, answers_match, backbone_label, dataset_info, find_bundles,
                     model_question, ordered_datasets, read_samples)


class EngineError(Exception):
    pass


def sniff_size(raw):
    """(width, height, content type) from PNG / JPEG / GIF headers; (512, 512, octet-stream) otherwise."""
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 24:
        w, h = struct.unpack(">II", raw[16:24])
        return w, h, "image/png"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", raw[6:10])
        return w, h, "image/gif"
    if raw[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(raw):
            if raw[i] != 0xFF:
                i += 1
                continue
            marker = raw[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", raw[i + 5:i + 9])
                return w, h, "image/jpeg"
            seg = struct.unpack(">H", raw[i + 2:i + 4])[0]
            i += 2 + seg
        return 512, 512, "image/jpeg"
    return 512, 512, "application/octet-stream"


def _blob(n, cx, cy, sx, sy):
    return [math.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) / 2) for y in range(n) for x in range(n)]


def _norm(v):
    lo, hi = min(v), max(v)
    return [round((x - lo) / (hi - lo), 3) if hi > lo else 0.0 for x in v]


class MockEngine:
    def __init__(self, models_dir, **_):
        self.models_dir = models_dir
        self.lock = threading.RLock()
        self.state, self.message, self.bundle = "empty", "No model loaded", None
        self._images = {}
        self.device = "mock"

    def bundles(self):
        found = find_bundles(self.models_dir)
        return found or [{"id": "mock", "label": "Mock model (no weights)", "path": None,
                          "datasets": ["slake", "vqarad", "pathvqa"]}]

    def load_bundle(self, bundle_id=None, path=None):
        with self.lock:
            self.state, self.message = "loading", f"Loading {bundle_id}"
            time.sleep(0.8)
            found = {b["id"]: b for b in self.bundles()}
            b = found.get(bundle_id) or next(iter(found.values()))
            meta = {"label": b["label"], "datasets": {d: {} for d in b["datasets"]}}
            if b.get("path"):
                with open(os.path.join(b["path"], BUNDLE_FILE), encoding="utf-8") as f:
                    meta = json.load(f)
            self.bundle = {"id": b["id"], "path": b.get("path"), "meta": meta,
                           "datasets": ordered_datasets(meta.get("datasets", {})),
                           "samples": read_samples(b["path"]) if b.get("path") else []}
            self._images.clear()
            self.state, self.message = "ready", "Ready"

    def info(self):
        out = {"state": self.state, "message": self.message, "device": "mock", "precision": "n/a", "mock": True}
        if self.bundle:
            meta = self.bundle["meta"]
            bbs = meta.get("backbones") or ["convnext_small.fb_in22k_ft_in1k_384", "tf_efficientnetv2_s.in21k_ft_in1k"]
            out["model"] = {"id": self.bundle["id"], "label": meta.get("label", self.bundle["id"]),
                            "created": meta.get("created"), "notebook": meta.get("notebook"),
                            "backbones": [backbone_label(x) for x in bbs],
                            "datasets": [{**dataset_info(d), **({"detail": meta["datasets"][d]["detail"]}
                                                                if (meta.get("datasets") or {}).get(d, {}).get("detail") else {}),
                                          "ensemble": [
                                {"model": backbone_label(x), "weight": 0.5, "tta": True} for x in bbs]}
                                for d in self.bundle["datasets"]],
                            "benchmark": meta.get("benchmark"), "img_size": 384, "n_answers": 0,
                            "n_samples": len(self.bundle["samples"])}
        return out

    def suggestions(self):
        return SUGGESTED

    def add_image(self, raw, name="image"):
        with self.lock:
            if len(raw) < 16:
                raise EngineError("Could not read this file as an image.")
            key = hashlib.md5(raw).hexdigest()
            w, h, ctype = sniff_size(raw)
            self._images[key] = {"raw": raw, "ctype": ctype, "w": w, "h": h, "name": name}
            # pretend the network input is the image letterboxed into a square (like the real engine)
            s = max(w, h)
            box = [-(s - w) / 2 / w, -(s - h) / 2 / h, s / w, s / h]
            return {"image_id": key, "name": name, "width": w, "height": h, "overlay_box": box,
                    "content_box": [0, 0, 1, 1]}

    def image_png(self, image_id, which):
        im = self._images.get(image_id)
        if im is None:
            raise EngineError("This image is no longer in memory. Please upload it again.")
        return im["raw"], im["ctype"]

    def ask(self, image_id, question, dataset, reference=None, maps=True):
        with self.lock:
            if image_id not in self._images:
                raise EngineError("This image is no longer in memory. Please upload it again.")
            if not (question or "").strip():
                raise EngineError("Type a question first.")
            time.sleep(0.5)
            q = model_question(question)
            h = hashlib.md5((image_id + q + dataset).encode()).digest()
            closed = q.split()[0] in ("is", "are", "does", "do", "was", "can", "could", "has", "have", "did")
            if closed:
                answer = "yes" if h[0] % 2 else "no"
                p = 0.55 + (h[1] / 255) * 0.44
                alts = [{"answer": answer, "p": p}, {"answer": "no" if answer == "yes" else "yes", "p": 1 - p}]
            else:
                pool = (["lung", "liver", "brain", "kidney", "heart", "ct", "mri", "x-ray", "abdomen", "chest"]
                        if dataset != "pathvqa" else ["necrosis", "inflammation", "fibrosis", "hemorrhage", "edema"])
                ps = sorted([(h[k] + 1) for k in range(5)], reverse=True)
                tot = sum(ps) * 1.15
                names = [pool[(h[6] + k * 3) % len(pool)] for k in range(5)]
                names = list(dict.fromkeys(names)) + [x for x in pool if x not in names]
                alts = [{"answer": names[k], "p": ps[k] / tot} for k in range(5)]
                answer, p = alts[0]["answer"], alts[0]["p"]
            n = 24
            att = _norm(_blob(n, 6 + h[2] % 12, 6 + h[3] % 12, 3.0, 2.5))
            cam = _norm([a + 0.6 * b for a, b in zip(_blob(n, 6 + h[4] % 12, 6 + h[5] % 12, 2.5, 3.5),
                                                     _blob(n, 6 + h[3] % 12, 6 + h[2] % 12, 4, 4))])
            bbs = ["convnext_small.fb_in22k_ft_in1k_384", "tf_efficientnetv2_s.in21k_ft_in1k"]
            maps_out = {"grid": [n, n],
                        "attention": {"ensemble": att, bbs[0]: att, bbs[1]: _norm(list(reversed(att)))},
                        "gradcam": {"ensemble": cam, bbs[0]: cam, bbs[1]: _norm(list(reversed(cam)))},
                        "gradcam_empty": False,
                        "sources": [{"id": "ensemble", "name": "Ensemble"}] + [{"id": b, "name": backbone_label(b)} for b in bbs]}
            return {"question": question.strip(), "model_question": q, "dataset": dataset, "answer": answer,
                    "confidence": p, "kind": "closed" if closed else "open", "p_closed": 0.97 if closed else 0.04,
                    "alternatives": alts, "yes_no": {"yes": p if answer == "yes" else 1 - p, "no": p if answer == "no" else 1 - p},
                    "scale": {"fine": 0.35 + h[7] / 255 * 0.4, "coarse": 0.65 - h[7] / 255 * 0.4},
                    "models": [{"id": b, "name": backbone_label(b), "weight": 0.5, "tta": k == 0,
                                "answer": answer, "confidence": max(0.0, p - 0.05 * k), "agrees": True}
                               for k, b in enumerate(bbs)],
                    "heatmaps": maps_out if maps else None, "reference": reference or None,
                    "reference_match": answers_match(answer, reference) if reference else None, "elapsed_ms": 500}

    def reliance(self, image_id, question, dataset):
        with self.lock:
            time.sleep(0.6)
            r = self.ask(image_id, question, dataset, maps=False)
            h = hashlib.md5((image_id + question).encode()).digest()
            p_other = 0.3 + h[0] / 255 * 0.5
            others = [{"answer": r["answer"] if k % 2 else ("no" if r["answer"] == "yes" else "other"),
                       "p_same": max(0.0, min(1.0, p_other + (k - 1.5) * 0.08))} for k in range(4)]
            return {"available": True, "answer": r["answer"], "p_image": r["confidence"], "p_other": p_other,
                    "delta": r["confidence"] - p_other, "changed": sum(o["answer"] != r["answer"] for o in others),
                    "n": 4, "others": others}

    def samples(self):
        return [] if self.bundle is None else self.bundle["samples"]
