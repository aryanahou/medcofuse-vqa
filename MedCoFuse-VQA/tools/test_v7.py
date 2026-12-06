#!/usr/bin/env python3
"""Test of the v7.1 path with random weights, no internet (about 2-4 min on a CPU):

  1. a fake MyDrive/medvqa_v7 (export + Stage R run records with added answer classes, an older and a v7-style run
     that must be ignored), as the v7.1 notebook leaves it;
  2. tools/build_bundle.py on it (test splits replaced by synthetic images): VQA-RAD must come from the newest v7.1
     standard runs, with the added answers, and the app must agree 100 % with the notebook's own predictions;
  3. the engine's answer-list padding: the v3 predictors give exactly the answers of a bundle without the added answers;
  4. tools/package_app.py: the zip (permissions, line endings, .safetensors), unzipped and loaded again;
  5. the server started from the unzipped folder: upload, ask.

    python tools/test_v7.py
    python tools/test_v7.py --keep DIR     # keep the fake Drive in DIR (and DIR/test_rows.pkl for MEDVQA_TEST_ROWS)
"""
import csv
import io
import json
import os
import pickle
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from selftest import ANSWERS, ARCH, BACKBONES, VOCAB, check, synthetic_png  # noqa: E402

EXTRA = ["hilar adenopathy", "t2 weighted"]
ORDER = ["pathvqa", "slake", "vqarad"]
SHORT = {b: b.split(".")[0] for b in BACKBONES}
NET = {f: ARCH[f] for f in ("d_model", "n_heads", "n_latents", "n_resampler_layers", "n_fusion_layers", "dropout",
                            "multi_scale", "drop_path", "text_encoder")}
QUESTIONS = ["what is shown?", "which organ is abnormal?", "is this image normal?", "is there a mass?"]


def text_encoder(path):
    from transformers import BertConfig, BertTokenizer
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "vocab.txt"), "w") as f:
        f.write("\n".join(VOCAB + EXTRA) + "\n")
    BertTokenizer(os.path.join(path, "vocab.txt")).save_pretrained(path)
    tcfg = BertConfig(vocab_size=len(VOCAB) + len(EXTRA), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                      intermediate_size=128)
    tcfg.save_pretrained(path)
    return tcfg


def compact(m):
    names = {n for n, _ in m.named_parameters()}
    return {n: (v.half() if n in names and v.is_floating_point() else v.clone()) for n, v in m.state_dict().items()}


def make_checkpoints(v3_dir, v7_dir, tcfg):
    """v3 checkpoints (base answers), and v7.1 standard ones: v3 + noise + the added answers (as the notebook's
    load_start builds them, with a high bias so that they get predicted), an older standard run, a v7 gentle one."""
    import torch
    from medvqa.model import MedCoFuseV3
    out = {}
    for k, bb in enumerate(BACKBONES):
        torch.manual_seed(k)
        m = MedCoFuseV3(bb, len(ANSWERS), len(ORDER) + 1, NET, tcfg)
        with torch.no_grad():
            m.ans_sem.normal_()
            m.resampler.scale_gate.weight.normal_(0, 0.5)
            m.type_head[-1].bias.fill_(0.0)
        v3 = compact(m)
        p_v3 = os.path.join(v3_dir, f"{SHORT[bb]}_aaaa1111_epoch11.pt")
        torch.save(v3, p_v3)
        std = {}
        g = torch.Generator().manual_seed(100 + k)
        for n, v in v3.items():
            if n in ("ans_sem", "ans_free", "ans_bias"):
                extra = torch.randn((len(EXTRA),) + tuple(v.shape[1:]), generator=g).to(v.dtype)
                if n == "ans_free":
                    extra.zero_()
                if n == "ans_bias":
                    extra.fill_(4.0)
                std[n] = torch.cat([v, extra])
            elif v.is_floating_point() and v.dim() >= 2:
                std[n] = (v.float() + 0.01 * torch.randn(v.shape, generator=g)).to(v.dtype)
            else:
                std[n] = v.clone()
        p_std = os.path.join(v7_dir, f"rad_standard_{SHORT[bb]}_bbbb2222_epoch09.pt")
        p_old = os.path.join(v7_dir, f"rad_standard_{SHORT[bb]}_cccc3333_epoch14.pt")
        p_gentle = os.path.join(v7_dir, f"rad_standard_{SHORT[bb]}_dddd4444_epoch05.pt")
        torch.save(std, p_std)
        torch.save(std, p_old)                                       # an older v7.1 run: the newer one must win
        torch.save(std, p_gentle)
        out[bb] = dict(v3=p_v3, std=p_std, old=p_old, gentle=p_gentle)
    return out


def write_probe(models_dir, bid, enc_dir, answers, datasets):
    path = os.path.join(models_dir, bid)
    os.makedirs(path, exist_ok=True)
    shutil.copytree(enc_dir, os.path.join(path, "text_encoder"), dirs_exist_ok=True)
    with open(os.path.join(path, "answers.json"), "w") as f:
        json.dump(answers, f)
    meta = {"format": "medcofuse-app-bundle/1", "label": bid, "backbones": BACKBONES, "dataset_order": ORDER,
            "n_dataset_tokens": len(ORDER) + 1, "arch": ARCH, "answers_file": "answers.json",
            "text_encoder_dir": "text_encoder", "answer_canon": True, "datasets": datasets}
    with open(os.path.join(path, "bundle.json"), "w") as f:
        json.dump(meta, f, indent=1)


def test_rows(seed0):
    rows = []
    for i, w in enumerate(("here", "now", "please")):          # distinct questions: the notebook comparison matches on them
        raw = synthetic_png(seed0 + i, mode="RGB" if i % 2 else "L")
        for q in QUESTIONS:
            rows.append({"raw": raw, "question": f"{q[:-1]} {w}?"})
    return rows


def main():
    import numpy as np
    from medvqa.common import YESNO, norm_text
    from medvqa.engine import Engine, combine, decide

    keep = sys.argv[sys.argv.index("--keep") + 1] if "--keep" in sys.argv else None
    if keep:
        os.makedirs(keep, exist_ok=True)
    tmp = os.path.abspath(keep) if keep else tempfile.mkdtemp(prefix="medvqa_v7test_")
    print("v7.1 test in", tmp, flush=True)
    try:
        drive = os.path.join(tmp, "MyDrive")
        v3_dir, v7_dir = os.path.join(drive, "medvqa_v3"), os.path.join(drive, "medvqa_v7")
        exp, runs = os.path.join(v7_dir, "export"), os.path.join(v7_dir, "runs")
        for d in (v3_dir, exp, runs):
            os.makedirs(d)
        enc = os.path.join(tmp, "bert_tiny")
        tcfg = text_encoder(enc)
        ck = make_checkpoints(v3_dir, v7_dir, tcfg)
        A = ANSWERS + EXTRA

        # --- what the notebook would have computed: a probe bundle with the intended configuration ---------------
        probe_models = os.path.join(tmp, "probe_models")
        std_tta = {BACKBONES[0]: True, BACKBONES[1]: False}
        intended = {
            "pathvqa": {"ensemble_weights": [1.0, 0.0], "models": {bb: {"weights": ck[bb]["v3"], "use_tta": False} for bb in BACKBONES}},
            "slake": {"ensemble_weights": [0.5, 0.5], "models": {bb: {"weights": ck[bb]["v3"], "use_tta": bb == BACKBONES[0]} for bb in BACKBONES}},
            "vqarad": {"ensemble_weights": [0.5, 0.5], "models": {bb: {"weights": ck[bb]["std"], "use_tta": std_tta[bb]} for bb in BACKBONES}}}
        write_probe(probe_models, "probe", enc, A, intended)
        eng = Engine(probe_models, device="cpu")
        eng.load_bundle("probe")
        data, parts, rad_rows = {}, {bb: [] for bb in BACKBONES}, []
        for k, d in enumerate(ORDER):
            rows = test_rows(10 * k)
            for i in range(0, len(rows), len(QUESTIONS)):
                group = rows[i:i + len(QUESTIONS)]
                img = eng.prepare(group[0]["raw"], "x")
                qs = [norm_text(r["question"]) for r in group]
                res = eng.predict(img, qs, d, raw=True)
                if d == "vqarad":
                    var, members = eng._ensemble(img, qs, d)
                    for m in members:
                        parts[m["bb"]].append(m["part"])
                for j, (r, p) in enumerate(zip(group, res)):
                    # 3 of 4 answers = the prediction (so cases can be picked), 1 deliberately wrong
                    r["answer"] = p["answer"] if j != 1 else ("brain" if p["answer"] != "brain" else "liver")
                    r["question"] = qs[j]
            data[d] = rows
        rad_preds = [p for g in range(0, len(data["vqarad"]), 4) for p in eng.predict(
            eng.prepare(data["vqarad"][g]["raw"], "x"), [r["question"] for r in data["vqarad"][g:g + 4]], "vqarad", raw=True)]
        check(any(p["answer"] in EXTRA for p in rad_preds), "the v7.1 VQA-RAD models predict their added answer classes")
        del eng

        # --- the fake Drive: export, test_predictions.csv, run records ---------------------------------------------
        rel = lambda p: os.path.relpath(p, exp)
        pred = {"version": 7, "backbones": BACKBONES, "vqarad_model": "Stage R, clean protocol (v7)", "datasets": {
            "pathvqa": {"ensemble_weights": [1.0, 0.0], "models": {bb: {"weights": rel(ck[bb]["v3"]), "use_tta": False} for bb in BACKBONES}},
            "slake": {"ensemble_weights": [0.5, 0.5], "models": {bb: {"weights": rel(ck[bb]["v3"]), "use_tta": bb == BACKBONES[0]} for bb in BACKBONES}},
            "vqarad": {"ensemble_weights": [1.0, 0.0], "models": {bb: {"weights": rel(ck[bb]["gentle"]), "use_tta": False} for bb in BACKBONES}}}}
        with open(os.path.join(exp, "predictors.json"), "w") as f:
            json.dump(pred, f)
        with open(os.path.join(exp, "answers.json"), "w") as f:
            json.dump(ANSWERS, f)
        with open(os.path.join(exp, "config.json"), "w") as f:
            json.dump({**ARCH, "text_encoder": enc, "dataset_order": ORDER, "n_dataset_tokens": len(ORDER) + 1,
                       "answer_canon": True, "version": 7}, f)
        with open(os.path.join(exp, "writer.json"), "w") as f:
            json.dump({"decision": {"use_writer": True}}, f)
        ids = {}
        with open(os.path.join(exp, "test_predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["", "dataset", "split", "img", "question", "answer", "is_closed", "bench_type", "paper_type",
                        "label", "pred", "conf", "p_closed", "correct", "correct_exact"])
            n = 7000
            for d in ORDER:
                for r in data[d]:
                    ids[id(r)] = n
                    w.writerow([n, d, "test", 0, r["question"], r["answer"], r["answer"] in YESNO, "closed", "closed",
                                0, "lung", 0.5, 0.5, False, False])
                    n += 1
        rad_ids = np.array([ids[id(r)] for r in data["vqarad"]])
        cat = lambda ps: {k: np.concatenate([p[k] for p in ps]) for k in ps[0]}

        def run_record(bb, protocol, best, ckpt, extra):
            R = {"ckpt": ckpt, "use_tta": std_tta[bb], "test_rows": rad_ids, "test": cat(parts[bb]),
                 "val_rows": rad_ids[:2], "val": {k: v[:2] for k, v in cat(parts[bb]).items()}}
            return {"name": bb, "tag": "t", "protocol": protocol, "extra_answers": extra, "history": [{}] * 9,
                    "best_paths": {("best" if best else "last"): ckpt}, "results": {"vqarad": R}}

        t = time.time()
        for bb in BACKBONES:
            recs = [("rad_standard_%s_old.pkl", run_record(bb, "standard", True, ck[bb]["old"], EXTRA), t - 300),
                    ("rad_standard_%s_gentle.pkl", run_record(bb, "standard", False, ck[bb]["gentle"], EXTRA), t - 50),
                    ("rad_standard_%s_new.pkl", run_record(bb, "standard", True,
                                                           "/content/drive/MyDrive/medvqa_v7/" + os.path.basename(ck[bb]["std"]), EXTRA), t - 100),
                    ("rad_clean_%s.pkl", run_record(bb, "clean", False, ck[bb]["gentle"], []), t)]
            for name, rec, mt in recs:
                p = os.path.join(runs, name % SHORT[bb])
                with open(p, "wb") as f:
                    pickle.dump(rec, f)
                os.utime(p, (mt, mt))
        print("fake MyDrive/medvqa_v7 ready", flush=True)

        # --- 2. the bundle builder ---------------------------------------------------------------------------------
        import build_bundle as bbd
        bbd.MIN_CONF = {"closed": 0.0, "open": 0.0}
        fake = {d: [dict(raw=r["raw"], question=r["question"], answer=r["answer"], native_type=None, meta={},
                         md5=__import__("hashlib").md5(r["raw"]).hexdigest(), is_closed=r["answer"] in YESNO,
                         bench_type="closed" if r["answer"] in YESNO else "open") for r in data[d]] for d in ORDER}
        with open(os.path.join(tmp, "test_rows.pkl"), "wb") as f:
            pickle.dump(fake, f)
        bbd.load_test = lambda d: [dict(r) for r in fake[d]]
        out = os.path.join(tmp, "app_models", "v7_1")
        sys.argv = ["build_bundle.py", "--export", exp, "--out", out, "--label", "MedCoFuse-VQA v7.1 (test)",
                    "--cases", "slake=1,vqarad=2,pathvqa=1", "--questions-per-case", "3", "--device", "cpu"]
        buf = io.StringIO()
        real_stdout = sys.stdout
        sys.stdout = Tee(real_stdout, buf)
        try:
            bbd.main()
        finally:
            sys.stdout = real_stdout
        log = buf.getvalue()
        with open(os.path.join(out, "bundle.json")) as f:
            meta = json.load(f)
        with open(os.path.join(out, "answers.json")) as f:
            check(json.load(f) == A, "answers.json = the export's answers + the standard runs' added answers")
        rad = meta["datasets"]["vqarad"]
        got = {bb: os.path.basename(m["weights"]) for bb, m in rad["models"].items()}
        check(got == {bb: os.path.basename(ck[bb]["std"]) for bb in BACKBONES},
              "VQA-RAD uses the newest v7.1 standard checkpoints (older and v7-style runs ignored)")
        check(rad["ensemble_weights"] == [0.5, 0.5] and [m["use_tta"] for m in rad["models"].values()] == [True, False],
              "VQA-RAD ensemble weights 0.5/0.5 and each run's TTA choice")
        check(meta["datasets"]["slake"]["models"][BACKBONES[0]]["weights"].endswith(os.path.basename(ck[BACKBONES[0]]["v3"])),
              "SLAKE and PathVQA keep the export's checkpoints")
        check(meta["notebook"] == "MedCoFuse_VQA_v7_1.ipynb" and meta["vqarad_model"]["extra_answers"] == len(EXTRA),
              "bundle.json records the v7.1 VQA-RAD model")
        b = meta["benchmark"]["datasets"]["vqarad"]
        check(b.get("agreement") == 100.0 and abs(b["overall"] - b["notebook_overall"]) < 1e-6,
              f"VQA-RAD: the app reproduces the notebook's standard ensemble ({b['overall']:.1f} % = {b['notebook_overall']:.1f} %, "
              f"agreement {b.get('agreement')} % of {b.get('n_compared')})")
        check("does not reproduce" not in log, "no reproduction warning")
        check(meta["samples"]["cases"] >= 3, f"{meta['samples']['cases']} sample cases picked and verified")

        # --- 3. padding: v3 predictors in a bundle with more answers = the same v3 predictors alone -------------------
        eng = Engine(os.path.dirname(out), device="cpu")
        eng.load_bundle("v7_1")
        base_models = os.path.join(tmp, "base_models")
        write_probe(base_models, "base", enc, ANSWERS, {d: intended[d] for d in ("slake", "pathvqa")})
        eng0 = Engine(base_models, device="cpu")
        eng0.load_bundle("base")
        worst = 0.0
        for d in ("slake", "pathvqa"):
            for g in range(0, len(data[d]), 4):
                qs = [r["question"] for r in data[d][g:g + 4]]
                r1 = eng.predict(eng.prepare(data[d][g]["raw"], "x"), qs, d, raw=True)
                r0 = eng0.predict(eng0.prepare(data[d][g]["raw"], "x"), qs, d, raw=True)
                assert [a["answer"] for a in r1] == [a["answer"] for a in r0], (r1, r0)
                worst = max(worst, max(abs(a["confidence"] - c["confidence"]) for a, c in zip(r1, r0)))
        check(worst < 1e-5, f"v3 predictors padded to {len(A)} answers = unpadded (max confidence difference {worst:.1e})")
        ref = [eng.predict(eng.prepare(data["vqarad"][g]["raw"], "x"), [r["question"] for r in data["vqarad"][g:g + 4]],
                           "vqarad", raw=True) for g in range(0, len(data["vqarad"]), 4)]
        del eng, eng0

        # --- 4. the downloadable zip ---------------------------------------------------------------------------------
        import package_app
        zpath = os.path.join(tmp, "MedCoFuse-VQA_test.zip")
        sys.argv = ["package_app.py", out, zpath, "--stage", os.path.join(tmp, "stage")]
        package_app.main()
        with zipfile.ZipFile(zpath) as z:
            infos = {i.filename: i for i in z.infolist()}
            top = "MedCoFuse-VQA/"
            check(all(n.startswith(top) for n in infos), "everything unpacks into one MedCoFuse-VQA folder")
            for f in ("Start on Mac.command", "start.sh"):
                check((infos[top + f].external_attr >> 16) & 0o111 == 0o111, f"'{f}' keeps its executable bit")
            check(b"\r\n" in z.read(top + "Start on Windows.bat") and b"\r\n" not in z.read(top + "start.sh"),
                  "Windows launcher has CRLF line ends, the shell script LF")
            st = [n for n in infos if n.endswith(".safetensors")]
            check(len(st) == 4 and all(infos[n].compress_type == zipfile.ZIP_STORED for n in st),
                  f"{len(st)} .safetensors weights (2 v3 + 2 standard), stored uncompressed")
            check(not any(n.endswith(".pt") for n in infos), "no pickled .pt checkpoints in the zip")
            app_json = json.loads(z.read(top + "app.json"))
            check(app_json["hub"] is None and app_json["default_model"] == "v7_1", "app.json: offline, model v7_1")
            unz = os.path.join(tmp, "unzipped")
            z.extractall(unz)
        app_dir = os.path.join(unz, "MedCoFuse-VQA")
        eng = Engine(os.path.join(app_dir, "models"), device="cpu")
        eng.load_bundle("v7_1")
        again = [eng.predict(eng.prepare(data["vqarad"][g]["raw"], "x"), [r["question"] for r in data["vqarad"][g:g + 4]],
                             "vqarad", raw=True) for g in range(0, len(data["vqarad"]), 4)]
        same = all(a["answer"] == b_["answer"] and abs(a["confidence"] - b_["confidence"]) < 1e-4
                   for x, y in zip(ref, again) for a, b_ in zip(x, y))
        check(same, "the unzipped app (safetensors) answers exactly like the bundle built from the checkpoints")
        del eng

        # --- 5. the server, started from the unzipped folder ------------------------------------------------------------
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        srv = subprocess.Popen([sys.executable, os.path.join(app_dir, "server.py"), "--port", str(port), "--no-warmup",
                                "--device", "cpu"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            base = f"http://127.0.0.1:{port}"
            st = {}
            for _ in range(240):
                time.sleep(0.5)
                try:
                    st = json.load(urllib.request.urlopen(base + "/api/status", timeout=5))
                    if st.get("state") in ("ready", "error"):
                        break
                except OSError:
                    pass
            check(st.get("state") == "ready", f"server from the unzipped folder: model ready ({st.get('message')})")
            ds = {d["id"]: d for d in st["model"]["datasets"]}
            check("v7.1" in ds["vqarad"]["detail"] and ds["vqarad"]["ensemble"][0]["weight"] == 0.5,
                  "status shows the v7.1 VQA-RAD predictor")

            def post(path, body, ctype="application/json"):
                req = urllib.request.Request(base + path, data=body, headers={"Content-Type": ctype}, method="POST")
                return json.load(urllib.request.urlopen(req, timeout=120))
            meta_img = post("/api/images", synthetic_png(99), "image/png")
            for q in ("What is shown in this image", "Is this image normal?"):
                res = post("/api/ask", json.dumps({"image_id": meta_img["image_id"], "question": q,
                                                   "dataset": "vqarad"}).encode())
                check(res.get("answer") and res["kind"] in ("open", "closed") and "heatmaps" in res,
                      f"/api/ask '{q}' -> '{res['answer']}' ({res['kind']}, {100 * res['confidence']:.0f} %, "
                      f"{res['elapsed_ms']} ms)")
        finally:
            srv.terminate()
            try:
                out_txt = srv.communicate(timeout=20)[0]
            except subprocess.TimeoutExpired:
                srv.kill()
                out_txt = srv.communicate()[0]
            if "Traceback" in (out_txt or ""):
                print(out_txt[-3000:])
        print("\nALL v7.1 CHECKS PASSED", flush=True)
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


if __name__ == "__main__":
    main()
