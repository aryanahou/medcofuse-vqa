#!/usr/bin/env python3
"""End-to-end test of the app with a randomly initialised network (no checkpoint, no internet needed).

    python tools/selftest.py            # engine + HTTP server, CPU or GPU
    python tools/selftest.py --keep     # also keep the fake bundle (models/_selftest) to click through the UI

It builds a fake bundle in the notebooks' export format (float16 weights like compact_state, the same config
fields), loads it with the real engine, and checks: strict checkpoint loading, the ensemble decision, both heat maps,
image reliance, DICOM-free image decoding of PNG/JPEG/16-bit PNG, and every HTTP endpoint. Then the publishing path:
the bundle converted to .safetensors gives the same answers, it downloads from a fake Hugging Face server (with
dropped connections and corrupted files), and the app starts from that server the way the website does. The answers
are random; this tests the plumbing, not the model.
"""
import argparse
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

ANSWERS = ["yes", "no", "lung", "liver", "brain", "ct", "mri", "x-ray", "chest", "abdomen", "left", "right", "heart",
           "kidney", "axial", "coronal", "necrosis", "inflammation"]
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "?", ".", ",", "what", "is", "the", "this", "image", "which",
         "organ", "abnormal", "modality", "used", "to", "take", "where", "does", "show", "are", "there", "of", "in",
         "plane", "part", "body", "belong", "normal", "a", "an", "present"] + ANSWERS
ARCH = dict(d_model=128, n_heads=4, n_latents=16, n_resampler_layers=1, n_fusion_layers=1, dropout=0.1, multi_scale=True,
            drop_path=0.1, text_encoder="(selftest)", img_size=224, cache_px=256, trim_borders=True, max_q_len=40)
BACKBONES = ["convnext_small.fb_in22k_ft_in1k_384", "tf_efficientnetv2_s.in21k_ft_in1k"]


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg, flush=True)


def synthetic_png(seed, size=(300, 240), mode="L", bits=8):
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(seed)
    h, w = size[1], size[0]
    y, x = np.mgrid[0:h, 0:w]
    a = 60 + 80 * np.exp(-(((x - w * 0.5) / (w * 0.3)) ** 2 + ((y - h * 0.5) / (h * 0.35)) ** 2))
    a += 60 * np.exp(-(((x - rng.uniform(0.2, 0.8) * w) / 18) ** 2 + ((y - rng.uniform(0.2, 0.8) * h) / 18) ** 2))
    a += rng.normal(0, 6, a.shape)
    a = np.pad(np.clip(a, 0, 255), 20)           # black border: exercises the border trim
    buf = io.BytesIO()
    if bits == 16:
        Image.fromarray((a * 257).astype(np.uint16)).save(buf, format="PNG")
    elif mode == "RGB":
        Image.fromarray(np.stack([a] * 3, -1).astype(np.uint8)).save(buf, format="JPEG", quality=92)
    else:
        Image.fromarray(a.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def make_bundle(path):
    import torch
    from transformers import BertConfig, BertTokenizer
    from medvqa.model import MedCoFuseV3
    os.makedirs(os.path.join(path, "text_encoder"), exist_ok=True)
    with open(os.path.join(path, "text_encoder", "vocab.txt"), "w") as f:
        f.write("\n".join(VOCAB) + "\n")
    BertTokenizer(os.path.join(path, "text_encoder", "vocab.txt")).save_pretrained(os.path.join(path, "text_encoder"))
    tcfg = BertConfig(vocab_size=len(VOCAB), hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)
    tcfg.save_pretrained(os.path.join(path, "text_encoder"))
    with open(os.path.join(path, "answers.json"), "w") as f:
        json.dump(ANSWERS, f)
    os.makedirs(os.path.join(path, "weights"), exist_ok=True)
    order = ["pathvqa", "slake", "vqarad"]
    for k, bb in enumerate(BACKBONES):
        torch.manual_seed(k)
        m = MedCoFuseV3(bb, len(ANSWERS), len(order) + 1, {f: ARCH[f] for f in ARCH if f in (
            "d_model", "n_heads", "n_latents", "n_resampler_layers", "n_fusion_layers", "dropout", "multi_scale",
            "drop_path", "text_encoder")}, tcfg)
        with torch.no_grad():
            m.ans_sem.normal_()
            m.resampler.scale_gate.weight.normal_(0, 0.5)
        names = {n for n, _ in m.named_parameters()}
        sd = {n: (v.half() if n in names and v.is_floating_point() else v) for n, v in m.state_dict().items()}  # = compact_state
        torch.save(sd, os.path.join(path, "weights", f"{bb.split('.')[0]}_test.pt"))
    w = {bb: f"weights/{bb.split('.')[0]}_test.pt" for bb in BACKBONES}
    meta = {"format": "medcofuse-app-bundle/1", "label": "Self-test (random weights)", "created": "2026-01-01T00:00:00+00:00",
            "backbones": BACKBONES, "dataset_order": order, "n_dataset_tokens": len(order) + 1, "arch": ARCH,
            "answers_file": "answers.json", "text_encoder_dir": "text_encoder", "answer_canon": True,
            "datasets": {"slake": {"ensemble_weights": [0.5, 0.5], "models": {bb: {"weights": w[bb], "use_tta": i == 0} for i, bb in enumerate(BACKBONES)}},
                         "vqarad": {"ensemble_weights": [1.0, 0.0], "models": {bb: {"weights": w[bb], "use_tta": True} for bb in BACKBONES}},
                         "pathvqa": {"ensemble_weights": [0.25, 0.75], "models": {bb: {"weights": w[bb], "use_tta": False} for bb in BACKBONES}}}}
    with open(os.path.join(path, "bundle.json"), "w") as f:
        json.dump(meta, f, indent=1)
    os.makedirs(os.path.join(path, "samples"), exist_ok=True)
    cases = []
    for i, (d, ext, mode) in enumerate([("slake", ".png", "L"), ("slake", ".jpg", "RGB"), ("vqarad", ".png", "L"),
                                         ("vqarad", ".jpg", "RGB"), ("pathvqa", ".jpg", "RGB"), ("pathvqa", ".png", "L")]):
        fname = f"{d}-{i}{ext}"
        with open(os.path.join(path, "samples", fname), "wb") as f:
            f.write(synthetic_png(i, mode=mode))
        cases.append({"id": f"{d}-{i}", "file": fname, "dataset": d, "source": "synthetic", "title": f"Synthetic {i + 1}",
                      "subtitle": "2 questions", "questions": [
                          {"question": "Which organ is abnormal?", "answer": "lung", "kind": "open"},
                          {"question": "Is this image normal?", "answer": "no", "kind": "closed"}]})
    with open(os.path.join(path, "samples", "samples.json"), "w") as f:
        json.dump({"cases": cases}, f, indent=1)


def test_engine(models_dir):
    import numpy as np
    from medvqa.engine import Engine, EngineError, combine, decide
    print("engine:", flush=True)
    eng = Engine(models_dir)
    eng.load_bundle("_selftest")
    check(eng.state == "ready", f"bundle loaded on {eng.device}, 2 networks, checkpoints strict-checked")
    info = eng.info()
    check([d["id"] for d in info["model"]["datasets"]] == ["slake", "vqarad", "pathvqa"], "datasets listed in UI order")
    check(len(eng.samples()) == 6, "6 sample cases found")

    # the notebook's combine/decide on hand-made numbers
    lp = np.log(np.array([[0.7, 0.3]], np.float32))
    lo = np.full((1, len(ANSWERS)), -1e4, np.float32)
    lo[0, 2:] = np.log(np.full(len(ANSWERS) - 2, 1 / (len(ANSWERS) - 2)))
    lo[0, 3] = np.log(0.5)
    var = combine([dict(p_closed=np.array([0.2]), lp_yn=lp, lp_open=lo, gate=np.array([[0.5, 0.5]]))] * 2, [0.5, 0.5], eng.open_np)
    pred, conf, closed, yn, top5, top5_p = decide(var, eng.answers_arr)
    check(pred[0] == "liver" and not closed[0], "decide(): open branch picks the top open answer")
    var["p_closed"] = np.array([0.9])
    pred, conf, *_ = decide(var, eng.answers_arr)
    check(pred[0] == "yes" and abs(conf[0] - 0.7) < 1e-4, "decide(): closed branch renormalises yes/no")

    for k, raw in enumerate([synthetic_png(11), synthetic_png(12, mode="RGB"), synthetic_png(13, bits=16)]):
        meta = eng.add_image(raw, f"img{k}")
        ob, cb = meta["overlay_box"], meta["content_box"]
        check(cb[0] > 0 and cb[2] < 1 and ob[2] >= cb[2] - 1e-6, f"image {k}: border trimmed, overlay box covers the content")
    img_id = meta["image_id"]
    for d in ("slake", "vqarad", "pathvqa"):
        r = eng.ask(img_id, "Which organ is abnormal", d)
        hm = r["heatmaps"]
        n = hm["grid"][0] * hm["grid"][1]
        check(r["model_question"].endswith("?") and r["answer"] in ANSWERS, f"{d}: answer '{r['answer']}' ({r['kind']}), question normalised")
        check(all(len(v) == n for v in hm["attention"].values()) and all(len(v) == n for v in hm["gradcam"].values()),
              f"{d}: attention + Grad-CAM maps on a {hm['grid']} grid for {[s['name'] for s in hm['sources']]}")
        check(max(hm["attention"]["ensemble"]) == 1.0 and min(hm["attention"]["ensemble"]) == 0.0, f"{d}: maps normalised to [0, 1]")
        check(abs(sum(a["p"] for a in r["alternatives"][:2]) - 1) < 1e-3 if r["kind"] == "closed" else len(r["alternatives"]) == 5,
              f"{d}: alternatives consistent with the branch")
        check(len(r["models"]) == (1 if d == "vqarad" else 2), f"{d}: zero-weight networks are skipped")
        rel = eng.reliance(img_id, "Is this image normal?", d)
        check(rel["available"] and rel["n"] >= 2 and 0 <= rel["p_image"] <= 1, f"{d}: image reliance with {rel['n']} other images")
    r1 = eng.ask(img_id, "is this image normal?", "slake", reference="No")
    check(r1["reference_match"] in (True, False), "reference answer compared")
    p = eng.predict(eng.prepare(synthetic_png(14), "x"), ["what organ is this?", "is there a mass?"], "slake", raw=True)
    check(len(p) == 2 and len(p[0]["members"]) == 2, "batched predict() for the bundle builder")
    try:
        eng.ask("nope", "x?", "slake")
        check(False, "unknown image rejected")
    except EngineError:
        check(True, "unknown image id gives a readable error")
    try:
        eng.add_image(b"not an image at all, just text", "bad.txt")
        check(False, "garbage rejected")
    except EngineError:
        check(True, "a non-image upload gives a readable error")
    png, ctype = eng.image_png(img_id, "input")
    check(png[:8] == b"\x89PNG\r\n\x1a\n" and ctype == "image/png", "network-input PNG served")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_server(models_dir, bundle_id=None, public=False, hub=None):
    import server
    port = free_port()
    args = argparse.Namespace(models=models_dir, model=bundle_id, host="127.0.0.1", port=port, device="auto", no_amp=False,
                              mock=False, open=False, verbose=False, public=public, no_warmup=False, hub=hub,
                              revision=None, offline=False)
    app = server.App(args)
    server.Handler.app = app
    if hub:
        app.start_from_hub(hub, None, None, bundle_id)
    else:
        app.start_loading(bundle_id)
    httpd = server.ThreadingHTTPServer(("127.0.0.1", port), server.Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return app, httpd, f"http://127.0.0.1:{port}"


def client(base):
    def get(path):
        with urllib.request.urlopen(base + path, timeout=120) as r:
            return r.status, r.headers.get("Content-Type"), r.read()

    def post(path, body, ctype="application/json", headers=None):
        req = urllib.request.Request(base + path, data=body, method="POST", headers={"Content-Type": ctype, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def wait_ready(seen=None):
        for _ in range(1200):
            st = json.loads(get("/api/status")[2])
            if seen is not None and st.get("download"):
                seen.append(st["download"])
            if st["state"] in ("ready", "error"):
                return st
            time.sleep(0.1)
        return st
    return get, post, wait_ready


def test_server(models_dir):
    print("server:", flush=True)
    app, httpd, base = start_server(models_dir, "_selftest")

    get, post, wait_ready = client(base)
    st = wait_ready()
    check(st["state"] == "ready", f"/api/status ready ({st['device']}, {st['precision']})")
    check(st["switchable"] is True, "a local server lets the user switch models")
    app.warm_thread.join(300)
    check(len(app.engine._pinned) > 0 and not app.engine._feats,
          f"warm-up: features of the sample images precomputed ({len(app.engine._pinned)} entries)")
    code, ctype, body = get("/")
    check(code == 200 and b"MedCoFuse" in body, "index page served")
    for f in ("app.js", "app.css", "favicon.svg"):
        check(get("/static/" + f)[0] == 200, f"/static/{f}")
    samples = json.loads(get("/api/samples")[2])["samples"]
    check(len(samples) == 6 and samples[0]["url"].startswith("/api/samples/"), "/api/samples")
    code, ctype, raw = get(samples[0]["url"])
    check(code == 200 and ctype.startswith("image/"), "sample image served")
    code, meta = post("/api/images", raw, "image/png", {"X-Filename": "case%201.png"})
    check(code == 200 and meta["name"] == "case 1.png", "/api/images upload")
    check(get(meta["display_url"])[0] == 200 and get(meta["input_url"])[0] == 200, "display + input PNGs")
    code, res = post("/api/ask", json.dumps({"image_id": meta["image_id"], "question": "Which organ is abnormal?",
                                             "dataset": "slake", "reference": "lung"}).encode())
    check(code == 200 and "heatmaps" in res and res["reference"] == "lung", f"/api/ask -> '{res.get('answer')}' in {res.get('elapsed_ms')} ms")
    code, rel = post("/api/reliance", json.dumps({"image_id": meta["image_id"], "question": "Is this image normal?",
                                                  "dataset": "slake"}).encode())
    check(code == 200 and rel["available"], "/api/reliance")
    check(not app.engine._feats, "a sample case and its reliance check reuse the warm-up features (no backbone pass)")
    code, err = post("/api/ask", json.dumps({"image_id": "missing", "question": "x", "dataset": "slake"}).encode())
    check(code == 400 and "upload" in err["error"].lower(), "errors come back as 400 + message")
    code, err = post("/api/images", b"", "image/png")
    check(code == 400, "empty upload rejected")
    try:
        code = get("/static/../server.py")[0]
    except urllib.error.HTTPError as e:
        code = e.code
    check(code == 404, "no path traversal out of static/")
    httpd.shutdown()


def test_portable(models_dir):
    print("portable bundle (.safetensors):", flush=True)
    from make_portable import make_portable
    from medvqa.engine import Engine
    meta = make_portable(os.path.join(models_dir, "_selftest"), os.path.join(models_dir, "_portable"), log=lambda *a: None)
    files = sorted(os.listdir(os.path.join(models_dir, "_portable", "weights")))
    check(files == sorted(f"{bb.split('.')[0]}_test.safetensors" for bb in BACKBONES), f"checkpoints converted once each: {files}")
    check(list(meta["datasets"]["vqarad"]["models"]) == [BACKBONES[0]], "a network with ensemble weight 0 is left out")
    check(meta["portable"] and all(m["weights"].startswith("weights/") for s in meta["datasets"].values()
                                   for m in s["models"].values()), "weights referenced inside the bundle")
    a, b = Engine(models_dir), Engine(models_dir)
    a.load_bundle("_selftest")
    b.load_bundle("_portable")
    raw = synthetic_png(31)
    qs = ["Which organ is abnormal?", "Is this image normal?", "What modality is used?"]
    worst = 0.0
    for d in ("slake", "vqarad", "pathvqa"):
        pa, pb = a.predict(a.prepare(raw), qs, d), b.predict(b.prepare(raw), qs, d)
        check([x["answer"] for x in pa] == [x["answer"] for x in pb], f"{d}: same answers from .pt and .safetensors")
        worst = max(worst, max(abs(x["confidence"] - y["confidence"]) for x, y in zip(pa, pb)))
    check(worst < 1e-5, f"same confidences (largest difference {worst:.1e})")


def test_hub_start(models_dir, work):
    """The bundle published to a (fake) Hugging Face model repository, downloaded, and served the way the website
    runs it (--public)."""
    import test_hub
    repo = os.path.join(work, "repo")
    shutil.copytree(os.path.join(models_dir, "_portable"), os.path.join(repo, "v9"))
    with open(os.path.join(repo, "README.md"), "w") as f:
        f.write("model card")
    fake = test_hub.run(repo, work)
    print("app started from the model repository (public website mode):", flush=True)
    dest = os.path.join(work, "site_models")
    app, httpd, base = start_server(dest, None, public=True, hub=test_hub.REPO)
    get, post, wait_ready = client(base)
    seen = []
    st = wait_ready(seen)
    check(st["state"] == "ready" and st["model"]["id"] == "v9", f"downloaded and loaded bundle v9 ({len(seen)} progress polls)")
    check(st["switchable"] is False and "download" not in st, "public mode: no model switching offered")
    code, err = post("/api/model", json.dumps({"id": "v9"}).encode())
    check(code == 403, "public mode: /api/model refused (403)")
    samples = json.loads(get("/api/samples")[2])["samples"]
    raw = get(samples[0]["url"])[2]
    code, meta = post("/api/images", raw, "image/png", {"X-Filename": "x.png"})
    code, res = post("/api/ask", json.dumps({"image_id": meta["image_id"], "question": samples[0]["questions"][0]["question"],
                                             "dataset": samples[0]["dataset"]}).encode())
    check(code == 200 and res["answer"], f"question answered from the downloaded bundle ('{res['answer']}')")
    httpd.shutdown()
    app2, httpd2, base2 = start_server(dest, None, public=True, hub=test_hub.REPO)
    fake.log.clear()
    st = client(base2)[2]()
    check(st["state"] == "ready" and not any(p.startswith("/cdn/") for p, _, _ in fake.log), "restart: nothing downloaded again")
    httpd2.shutdown()
    fake.close()
    os.environ.pop("HF_ENDPOINT", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the fake bundle in models/_selftest")
    args = ap.parse_args()
    models_dir = os.path.join(ROOT, "models") if args.keep else tempfile.mkdtemp(prefix="medvqa_selftest_")
    bundle = os.path.join(models_dir, "_selftest")
    if os.path.isdir(bundle):
        shutil.rmtree(bundle)
    print("building a fake bundle with random weights ...", flush=True)
    make_bundle(bundle)
    t0 = time.time()
    work = tempfile.mkdtemp(prefix="medvqa_selftest_hub_")
    try:
        test_engine(models_dir)
        test_server(models_dir)
        test_portable(models_dir)
        test_hub_start(models_dir, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(os.path.join(models_dir, "_portable"), ignore_errors=True)
        if not args.keep:
            shutil.rmtree(models_dir, ignore_errors=True)
    print(f"\nall checks passed in {time.time() - t0:.0f} s" + (f"; fake bundle kept in {bundle}" if args.keep else ""))


if __name__ == "__main__":
    main()
