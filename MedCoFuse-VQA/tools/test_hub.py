#!/usr/bin/env python3
"""Tests of the model download (medvqa/hub.py) against a fake Hugging Face server on localhost. Standard library
only; no internet needed.

    python tools/test_hub.py

tools/selftest.py runs the same tests on a real (random-weight) bundle and then starts the app from the fake server.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from medvqa import hub  # noqa: E402

REPO = "someone/medcofuse-vqa"


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg, flush=True)


class FakeHub:
    """Serves a folder as the model repository REPO: the revision and tree APIs, /resolve/ with a redirect to a
    "CDN" path that supports Range requests. Can cut a download short or corrupt it once, and add an unsafe path."""

    def __init__(self, folder, rate=None):
        self.folder = folder
        self.rate = rate              # bytes per second for file downloads (None: as fast as possible)
        self.sha = "a" * 40
        self.log = []                 # (path, had Authorization, Range header)
        self.cut_once, self.corrupt_once, self.extra_entries = set(), set(), []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, headers=None):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urllib.parse.urlparse(self.path)
                path = urllib.parse.unquote(u.path)
                fake.log.append((path, "Authorization" in self.headers, self.headers.get("Range")))
                api = f"/api/models/{REPO}/"
                if path.startswith(api + "revision/"):
                    return self._json({"id": REPO, "sha": fake.sha})
                if path.startswith(api + "tree/"):
                    entries = fake.entries()
                    page = int(urllib.parse.parse_qs(u.query).get("cursor", ["0"])[0])
                    half = len(entries) // 2
                    if page == 0:        # two pages, like the real API with many files
                        nxt = f"/api/models/{REPO}/tree/{fake.sha}?recursive=true&cursor=1"
                        return self._json(entries[:half], {"Link": f'<{nxt}>; rel="next"'})
                    return self._json(entries[half:])
                if path.startswith("/api/models/"):
                    return self.send_error(404)
                pre = f"/{REPO}/resolve/{fake.sha}/"
                if path.startswith(pre):
                    self.send_response(302)
                    self.send_header("Location", "/cdn/" + urllib.parse.quote(path[len(pre):]))
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path.startswith("/cdn/"):
                    rel = path[len("/cdn/"):]
                    full = os.path.join(fake.folder, *rel.split("/"))
                    if not os.path.isfile(full):
                        return self.send_error(404)
                    with open(full, "rb") as f:
                        data = f.read()
                    if rel in fake.corrupt_once:
                        fake.corrupt_once.discard(rel)
                        data = bytes([data[0] ^ 1]) + data[1:]
                    start = 0
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        start = int(rng[6:].split("-")[0])
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    else:
                        self.send_response(200)
                    body = data[start:]
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    if rel in fake.cut_once:          # the connection drops half way
                        fake.cut_once.discard(rel)
                        self.wfile.write(body[:len(body) // 2])
                        self.wfile.flush()
                        self.close_connection = True
                        return
                    if fake.rate:
                        step = max(1, fake.rate // 20)
                        for i in range(0, len(body), step):
                            self.wfile.write(body[i:i + step])
                            time.sleep(0.05)
                    else:
                        self.wfile.write(body)
                    return
                self.send_error(404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def entries(self):
        out = []
        for r, _, fs in os.walk(self.folder):
            for f in sorted(fs):
                full = os.path.join(r, f)
                rel = os.path.relpath(full, self.folder).replace(os.sep, "/")
                with open(full, "rb") as fh:
                    data = fh.read()
                e = {"type": "file", "path": rel, "size": len(data),
                     "oid": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}
                if len(data) >= 1024 or rel.endswith((".safetensors", ".png", ".jpg")):   # LFS: sha256 of the content
                    e["oid"] = hashlib.sha1(rel.encode()).hexdigest()                    # (the pointer's oid)
                    e["lfs"] = {"oid": hashlib.sha256(data).hexdigest(), "size": len(data), "pointerSize": 130}
                out.append(e)
        out.append({"type": "directory", "path": "weights", "oid": "0" * 40, "size": 0})
        return out + self.extra_entries

    def close(self):
        self.httpd.shutdown()


def make_fake_repo(folder):
    """Two small bundles, a model card and a folder that is not a bundle."""
    import random
    rng = random.Random(0)
    for b in ("v4", "v5"):
        os.makedirs(os.path.join(folder, b, "weights"))
        os.makedirs(os.path.join(folder, b, "samples"))
        with open(os.path.join(folder, b, "bundle.json"), "w") as f:
            json.dump({"label": b, "datasets": {}}, f)
        with open(os.path.join(folder, b, "weights", "net.safetensors"), "wb") as f:
            f.write(bytes(rng.getrandbits(8) for _ in range(3 * 1024 * 1024 + 17)))
        with open(os.path.join(folder, b, "samples", "case 1.png"), "wb") as f:
            f.write(bytes(rng.getrandbits(8) for _ in range(5000)))
        with open(os.path.join(folder, b, "answers.json"), "w") as f:
            json.dump(["yes", "no"], f)
    os.makedirs(os.path.join(folder, "notes"))
    with open(os.path.join(folder, "notes", "todo.txt"), "w") as f:
        f.write("not a bundle")
    with open(os.path.join(folder, "README.md"), "w") as f:
        f.write("# model card")


def same_tree(a, b, sub):
    for r, _, fs in os.walk(os.path.join(a, sub)):
        for f in fs:
            p = os.path.join(r, f)
            q = os.path.join(b, os.path.relpath(p, a))
            if not os.path.isfile(q) or open(p, "rb").read() != open(q, "rb").read():
                return False
    return True


def run(repo_folder, work):
    """All download tests on repo_folder (bundle folders at its top level). Returns the FakeHub (still running)."""
    print("model download (fake Hugging Face server):", flush=True)
    fake = FakeHub(repo_folder)
    os.environ["HF_ENDPOINT"] = fake.url
    os.environ["HF_TOKEN"] = "hf_test_token"
    hub.RETRY_WAIT = 0
    bundles = sorted(d for d in os.listdir(repo_folder) if os.path.isfile(os.path.join(repo_folder, d, "bundle.json")))
    dest = os.path.join(work, "models")
    msgs = []

    s = hub.HubSync(REPO, dest, log=msgs.append)
    got = s.run()
    check(got == bundles, f"bundles found and mirrored: {got}")
    check(all(same_tree(repo_folder, dest, b) for b in bundles), "every file identical to the repository")
    check(not os.path.exists(os.path.join(dest, "README.md")) and not os.path.exists(os.path.join(dest, "notes")),
          "files outside bundle folders (model card, other folders) are not downloaded")
    total = sum(os.path.getsize(os.path.join(r, f)) for b in bundles for r, _, fs in os.walk(os.path.join(repo_folder, b)) for f in fs)
    check(s.total == total and s.done == total, f"progress counts {total} bytes")
    cdn = [p for p, _, _ in fake.log if p.startswith("/cdn/")]
    check(all(p.endswith("/bundle.json") for p in cdn[-len(bundles):]), "bundle.json comes last (a bundle appears complete)")
    check(all(auth for p, auth, _ in fake.log if p.startswith("/api/")) and not any(auth for p, auth, _ in fake.log if p.startswith("/cdn/")),
          "the token goes to the hub's API, never to the storage it redirects to")

    fake.log.clear()
    s = hub.HubSync(REPO, dest, log=msgs.append)
    s.run()
    check(s.total == 0 and not any(p.startswith("/cdn/") for p, _, _ in fake.log), "second start: nothing downloaded")

    b0 = bundles[0]
    w = sorted(f for f in os.listdir(os.path.join(dest, b0, "weights")))[0]
    os.remove(os.path.join(dest, b0, "weights", w))
    with open(os.path.join(dest, b0, "answers.json"), "w") as f:
        f.write("[]")
    s = hub.HubSync(REPO, dest, log=msgs.append)
    s.run()
    check(same_tree(repo_folder, dest, b0), "a deleted file and a file of the wrong size are downloaded again")

    # a new revision: one file changed, one removed, one added
    backup = os.path.join(work, "backup")
    shutil.copytree(os.path.join(repo_folder, b0), backup)
    fake.sha = "b" * 40
    with open(os.path.join(repo_folder, b0, "answers.json"), "w") as f:
        json.dump(["yes", "no", "lung"], f)
    removed = os.path.join(b0, "samples", sorted(os.listdir(os.path.join(repo_folder, b0, "samples")))[0])
    os.remove(os.path.join(repo_folder, removed))
    with open(os.path.join(repo_folder, b0, "samples", "new case.png"), "wb") as f:
        f.write(b"\x89PNG" + b"x" * 2000)
    fake.log.clear()
    s = hub.HubSync(REPO, dest, log=msgs.append)
    s.run()
    fetched = sorted(p for p, _, _ in fake.log if p.startswith("/cdn/"))
    check(len(fetched) == 2 and same_tree(repo_folder, dest, b0), f"new revision: only the 2 changed files fetched ({fetched})")
    check(not os.path.exists(os.path.join(dest, removed)), "a file removed from the repository is removed locally")
    shutil.rmtree(os.path.join(repo_folder, b0))                    # back to the original files for the callers
    shutil.copytree(backup, os.path.join(repo_folder, b0))
    shutil.rmtree(backup)

    # interrupted and corrupted downloads
    shutil.rmtree(dest)
    big = max(((os.path.join(r, f)) for r, _, fs in os.walk(os.path.join(repo_folder, b0)) for f in fs), key=os.path.getsize)
    rel = os.path.relpath(big, repo_folder).replace(os.sep, "/")
    fake.cut_once.add(rel)
    small = os.path.join(b0, "answers.json").replace(os.sep, "/")
    fake.corrupt_once.add(small)
    fake.log.clear()
    s = hub.HubSync(REPO, dest, bundles=[b0], log=msgs.append)
    got = s.run()
    ranges = [r for p, _, r in fake.log if p == "/cdn/" + rel and r]
    check(got == [b0] and not os.path.exists(os.path.join(dest, bundles[-1])) if len(bundles) > 1 else got == [b0],
          "a bundles filter downloads only those bundles")
    check(ranges and same_tree(repo_folder, dest, b0), f"a dropped connection resumes with a Range request ({ranges[0]})")
    check(any("does not match" in m for m in msgs), "a corrupted file is detected by its hash and fetched again")

    # a bundle folder that exists locally but did not come from the hub is left alone
    dest2 = os.path.join(work, "models2")
    os.makedirs(os.path.join(dest2, b0))
    with open(os.path.join(dest2, b0, "bundle.json"), "w") as f:
        f.write('{"label": "built on Colab"}')
    got = hub.HubSync(REPO, dest2, log=msgs.append).run()
    check(b0 not in got and open(os.path.join(dest2, b0, "bundle.json")).read() == '{"label": "built on Colab"}',
          "a local bundle with the same name (e.g. built on Colab) is not overwritten")

    fake.extra_entries = [{"type": "file", "path": f"{b0}/../../evil.txt", "size": 4, "oid": "0" * 40}]
    try:
        hub.HubSync(REPO, os.path.join(work, "models3"), log=msgs.append).run()
        check(False, "unsafe path refused")
    except hub.HubError as e:
        check("unsafe" in str(e), "a file name escaping the models folder is refused")
    fake.extra_entries = []
    try:
        hub.HubSync("someone/other-repo", os.path.join(work, "models4"), log=msgs.append).run()
        check(False, "missing repo")
    except hub.HubError as e:
        check("not found" in str(e), "a missing / private repository gives a readable error")
    check(hub.parse_repo("https://huggingface.co/a/b/tree/v2") == ("a/b", "v2") and hub.parse_repo("a/b@main") == ("a/b", "main"),
          "repository names and URLs parsed")
    del os.environ["HF_TOKEN"]
    return fake


def main():
    work = tempfile.mkdtemp(prefix="medvqa_hubtest_")
    try:
        repo = os.path.join(work, "repo")
        make_fake_repo(repo)
        run(repo, work).close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("\nall download checks passed")


if __name__ == "__main__":
    main()
