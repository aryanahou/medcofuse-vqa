#!/usr/bin/env python3
"""MedCoFuse-VQA web app server (standard library HTTP server + the PyTorch engine).

    python server.py --open                # downloads the model named in app.json (first start), http://127.0.0.1:8000
    python server.py --model v4 --port 8080
    python server.py --offline             # only the bundles already in models/, no download
    python server.py --host 0.0.0.0        # reachable from other machines (LAN, Docker)
    python server.py --public              # for a public website: one fixed model, a request queue limit
    python server.py --mock                # interface only: fake answers, no PyTorch needed
"""
import argparse
import json
import mimetypes
import os
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
MAX_UPLOAD = 40 * 1024 * 1024
MAX_WAITING = 8                      # inference requests allowed to queue; more get "busy, try again"

sys.path.insert(0, HERE)
from medvqa import __version__                                     # noqa: E402
from medvqa.common import DATASET_INFO, dataset_info               # noqa: E402
from medvqa.hub import HubError, HubSync, load_config, parse_repo  # noqa: E402


class App:
    def __init__(self, args):
        self.args = args
        if args.mock:
            from medvqa.mock import EngineError, MockEngine
            self.engine = MockEngine(args.models)
        else:
            from medvqa.engine import Engine, EngineError
            self.engine = Engine(args.models, device=args.device, amp=not args.no_amp)
        self.EngineError = EngineError
        self.loading = None
        self.sync = None                  # HubSync while the model files are being downloaded
        self.warm_stop = self.warm_thread = None
        self.waiting = 0
        self.waiting_lock = threading.Lock()

    def busy(self):
        return self.loading is not None and self.loading.is_alive()

    def _load_now(self, bundle_id):
        if self.warm_stop is not None:
            self.warm_stop.set()
        self.engine.load_bundle(bundle_id)
        print(f"[model] loaded '{bundle_id}' on {self.engine.info()['device']}", flush=True)
        if not self.args.no_warmup and hasattr(self.engine, "warmup"):
            self.warm_stop = threading.Event()
            self.warm_thread = threading.Thread(target=self.engine.warmup, args=(self.warm_stop,), daemon=True)
            self.warm_thread.start()

    def _run(self, fn):
        def run():
            try:
                fn()
            except Exception as e:     # shown in the UI through /api/status
                self.sync = None
                self.engine.state, self.engine.message = "error", str(e)
                if not isinstance(e, (HubError, self.EngineError)):
                    traceback.print_exc()
                else:
                    print(f"[error] {e}", file=sys.stderr, flush=True)

        self.loading = threading.Thread(target=run, daemon=True)
        self.loading.start()

    def start_loading(self, bundle_id):
        if self.busy():
            return False
        self._run(lambda: self._load_now(bundle_id))
        return True

    def start_from_hub(self, repo, revision, only, first):
        """Serve the page at once; download the model files (or check they are current), then load."""
        def run():
            self.engine.state, self.engine.message = "loading", f"Checking {repo} for model files"
            self.sync = HubSync(repo, self.args.models, revision, only, log=lambda m: print(m, flush=True))
            try:
                self.sync.run()
            except HubError as e:
                if not self.engine.bundles():
                    raise HubError(f"Could not download the model: {e}")
                print(f"[hub] {e}\n[hub] continuing with the bundles already in {self.args.models}", flush=True)
            finally:
                self.sync = None
            self._load_now(pick_bundle(self.engine.bundles(), first))
        self._run(run)

    def status(self):
        info = self.engine.info()
        sync = self.sync
        if sync is not None and info.get("state") == "loading":
            p = sync.progress()
            info["download"] = p
            if p["total"]:
                info["message"] = (f"Downloading the model: {p['done'] / 1e6:.0f} of {p['total'] / 1e6:.0f} MB "
                                   f"from {p['repo']}")
        info.update(version=__version__, mock=bool(self.args.mock), switchable=not self.args.public,
                    bundles=[{k: b.get(k) for k in ("id", "label", "datasets", "created", "error")} for b in self.engine.bundles()],
                    suggestions=self.engine.suggestions(), domains={k: v["domain"] for k, v in DATASET_INFO.items()})
        return info

    def samples(self):
        out = []
        for i, s in enumerate(self.engine.samples()):
            d = s.get("dataset")
            out.append({"index": i, "id": s.get("id", f"case{i}"), "title": s.get("title") or f"Case {i + 1}",
                        "subtitle": s.get("subtitle", ""), "dataset": d, "dataset_info": dataset_info(d),
                        "source": s.get("source", ""), "url": f"/api/samples/{i}/image", "file": s.get("file"),
                        "questions": s.get("questions", []), "demo": bool(s.get("demo")),
                        "overlap": s.get("training_overlap")})
        return out


class Handler(BaseHTTPRequestHandler):
    server_version = "MedCoFuseVQA/" + __version__
    app: App = None

    # --- helpers ---------------------------------------------------------------------------------------------------
    def log_message(self, fmt, *args):
        code = str(args[1]) if len(args) > 1 else "5"
        if self.app.args.verbose or code[:1] in "45":
            sys.stderr.write("[http] %s %s\n" % (self.address_string(), fmt % args))

    def _send(self, code, body, ctype, cache=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, code, msg):
        self._json(code, {"error": msg})

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            raise ValueError("too large")
        return self.rfile.read(n) if n else b""

    def _json_body(self):
        try:
            return json.loads(self._body() or b"{}")
        except ValueError:
            raise self.app.EngineError("Malformed request.")

    def _guard(self, fn):
        try:
            fn()
        except self.app.EngineError as e:
            self._error(400, str(e))
        except BrokenPipeError:
            pass
        except Exception as e:
            traceback.print_exc()
            self._error(500, f"Internal error: {type(e).__name__}: {e}")

    def _queued(self, fn):
        """Run an inference request unless too many are already waiting for the model."""
        with self.app.waiting_lock:
            if self.app.waiting >= MAX_WAITING:
                return self._error(503, "The server is busy with other requests. Please try again in a moment.")
            self.app.waiting += 1
        try:
            self._guard(fn)
        finally:
            with self.app.waiting_lock:
                self.app.waiting -= 1

    def _ready(self):
        if self.app.engine.state != "ready":
            raise self.app.EngineError("The model is still loading." if self.app.engine.state == "loading"
                                       else f"No model is ready: {self.app.engine.message}")

    # --- GET -------------------------------------------------------------------------------------------------------
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/status":
            return self._guard(lambda: self._json(200, self.app.status()))
        if path == "/api/samples":
            return self._guard(lambda: self._json(200, {"samples": self.app.samples()}))
        parts = path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "images"] and parts[3] in ("display", "input"):
            def img():
                body, ctype = self.app.engine.image_png(parts[2], parts[3])
                self._send(200, body, ctype, cache=True)
            return self._guard(img)
        if len(parts) == 4 and parts[:2] == ["api", "samples"] and parts[3] == "image":
            def sample():
                samples = self.app.engine.samples()
                i = int(parts[2]) if parts[2].isdigit() else -1
                if not 0 <= i < len(samples):
                    return self._error(404, "No such sample.")
                with open(samples[i]["path"], "rb") as f:
                    body = f.read()
                ctype = mimetypes.guess_type(samples[i]["path"])[0] or "application/octet-stream"
                self._send(200, body, ctype)
            return self._guard(sample)
        if path == "/favicon.ico":
            return self._static("favicon.svg")
        self._error(404, "Not found.")

    def _static(self, rel):
        full = os.path.normpath(os.path.join(STATIC, rel))
        if not full.startswith(STATIC + os.sep) or not os.path.isfile(full):
            return self._error(404, "Not found.")
        with open(full, "rb") as f:
            body = f.read()
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
            ctype += "; charset=utf-8"
        self._send(200, body, ctype)

    # --- POST ------------------------------------------------------------------------------------------------------
    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/model":
            if self.app.args.public:
                return self._error(403, "This server runs one fixed model.")

            def model():
                bid = self._json_body().get("id")
                if bid not in {b["id"] for b in self.app.engine.bundles()}:
                    return self._error(404, f"No model bundle '{bid}'.")
                if not self.app.start_loading(bid):
                    return self._error(409, "Another model is still loading.")
                self._json(202, {"loading": bid})
            return self._guard(model)
        if path == "/api/images":
            def upload():
                self._ready()
                try:
                    raw = self._body()
                except ValueError:
                    return self._error(413, "The file is larger than 40 MB.")
                if not raw:
                    raise self.app.EngineError("The upload was empty.")
                name = urllib.parse.unquote(self.headers.get("X-Filename") or "image")[:200]
                meta = self.app.engine.add_image(raw, name)
                meta["display_url"] = f"/api/images/{meta['image_id']}/display"
                meta["input_url"] = f"/api/images/{meta['image_id']}/input"
                self._json(200, meta)
            return self._queued(upload)
        if path in ("/api/ask", "/api/reliance"):
            def infer():
                self._ready()
                req = self._json_body()
                image_id, question, dataset = req.get("image_id"), req.get("question", ""), req.get("dataset")
                if not image_id or not dataset:
                    raise self.app.EngineError("Upload an image and choose an image type first.")
                if path == "/api/ask":
                    res = self.app.engine.ask(image_id, question, dataset, reference=req.get("reference"))
                else:
                    res = self.app.engine.reliance(image_id, question, dataset)
                self._json(200, res)
            return self._queued(infer)
        self._error(404, "Not found.")


def pick_bundle(bundles, wanted):
    ids = [b["id"] for b in bundles]
    if not ids:
        raise HubError("No model bundle found.")
    if wanted and wanted not in ids:
        raise HubError(f"No bundle '{wanted}'; found: {ids}")
    return wanted or ids[-1]


def env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=os.environ.get("MEDVQA_MODELS", os.path.join(HERE, "models")),
                    help="folder with one sub-folder per model bundle (default: ./models)")
    ap.add_argument("--model", default=os.environ.get("MEDVQA_MODEL"),
                    help="bundle to load first (folder name; default: app.json, else the last one)")
    ap.add_argument("--hub", default=os.environ.get("MEDVQA_HUB"),
                    help="Hugging Face model repository to download the bundles from, user/name (default: app.json)")
    ap.add_argument("--revision", default=os.environ.get("MEDVQA_REVISION"), help="branch, tag or commit of --hub")
    ap.add_argument("--offline", action="store_true", default=env_flag("MEDVQA_OFFLINE"),
                    help="don't download anything; use the bundles in --models")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 ...")
    ap.add_argument("--no-amp", action="store_true", help="float32 on the GPU too (slower, no float16)")
    ap.add_argument("--public", action="store_true", default=env_flag("MEDVQA_PUBLIC"),
                    help="public website: visitors cannot switch the model (it would switch it for everyone)")
    ap.add_argument("--no-warmup", action="store_true", help="don't precompute the sample images' features")
    ap.add_argument("--mock", action="store_true", help="interface only: fake answers, no PyTorch or weights needed")
    ap.add_argument("--open", action="store_true", help="open the browser")
    ap.add_argument("--verbose", action="store_true", help="log every request")
    args = ap.parse_args()

    try:
        cfg = load_config()
        hub = None if args.offline else (args.hub or cfg.get("hub"))
        repo, rev = parse_repo(hub) if hub else (None, None)
    except HubError as e:
        sys.exit(f"error: {e}")
    revision = args.revision or rev or (cfg.get("revision") if not args.hub else None)
    cfg_default = None if args.hub else cfg.get("default_model")      # app.json's choice, for its own repository

    app = App(args)
    if repo:
        app.start_from_hub(repo, revision, None if args.hub else cfg.get("bundles"), args.model or cfg_default)
        source = f"model from huggingface.co/{repo}"
    else:
        bundles = app.engine.bundles()
        if not bundles:
            print(f"No model bundle found in {args.models}, and no model repository to download one from.\n"
                  "Use --hub user/name, build a bundle with tools/build_bundle.py (see README.md), "
                  "or run with --mock to try the interface.", file=sys.stderr)
            sys.exit(2)
        ids = [b["id"] for b in bundles]
        try:
            first = pick_bundle(bundles, args.model or (cfg_default if cfg_default in ids else None))
        except HubError as e:
            sys.exit(f"error: {e} (in {args.models})")
        app.start_loading(first)
        source = f"loading '{first}'"

    Handler.app = app
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}/"
    print(f"MedCoFuse-VQA {__version__} | {'MOCK MODE (fake answers) | ' if args.mock else ''}models: {args.models} | "
          f"{source} | open {url}", flush=True)
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
