"""Model bundles from a Hugging Face model repository, with the Python standard library only.

tools/publish.py puts each bundle in its own folder of the repository (<id>/bundle.json, <id>/weights/*.safetensors,
<id>/text_encoder/, <id>/samples/...). That is the layout of a models/ folder, so the repository is mirrored into one.
Files are checked against the repository's hashes, a broken download resumes, and a second run only downloads what
changed.

    python -m medvqa.hub                                   # the repository named in app.json, into ./models
    python -m medvqa.hub user/medcofuse-vqa --dest models  # any repository
"""
import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(APP_ROOT, "app.json")
MANIFEST = ".hub-manifest.json"
USER_AGENT = "medcofuse-vqa-app"
CHUNK = 1 << 20
RETRY_WAIT = 2                       # seconds, times the attempt number


class HubError(Exception):
    """A download problem the user can act on."""


def endpoint():
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def load_config(path=CONFIG_FILE):
    """app.json: where this copy of the app gets its models (written by tools/publish.py)."""
    try:
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise HubError(f"Could not read {path}: {e}")
    return cfg if isinstance(cfg, dict) else {}


def parse_repo(s):
    """'user/name', 'user/name@revision' or 'https://huggingface.co/user/name[/tree/revision]' -> (repo_id, revision)."""
    s = (s or "").strip().rstrip("/")
    s = re.sub(r"^(hf://|https?://(www\.)?huggingface\.co/)", "", s)
    rev = None
    m = re.fullmatch(r"(.+?)/tree/([^/]+)", s)
    if m:
        s, rev = m.group(1), urllib.parse.unquote(m.group(2))
    elif "@" in s:
        s, rev = s.split("@", 1)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", s) or s.startswith(("spaces/", "datasets/")):
        raise HubError(f"Not a Hugging Face model repository: '{s}' (expected user/name).")
    return s, rev or None


def token():
    """An access token, only needed for a private repository: HF_TOKEN, or the one `hf auth login` saved."""
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k, "").strip():
            return os.environ[k].strip()
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    try:
        with open(os.path.join(home, "token"), encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def _open(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    tok = token()
    if tok and url.startswith(endpoint() + "/"):
        req.add_unredirected_header("Authorization", f"Bearer {tok}")   # never sent on to the storage CDN
    return urllib.request.urlopen(req, timeout=timeout)


def _get_json(url, repo):
    try:
        with _open(url) as r:
            return json.loads(r.read().decode("utf-8")), r.headers.get("Link", "")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            raise HubError(f"The model repository '{repo}' was not found on {endpoint()}, or it is private "
                           f"(then set HF_TOKEN to an access token that can read it).")
        raise HubError(f"{endpoint()} answered {e.code} for {url}")
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        raise HubError(f"Could not reach {endpoint()}: {getattr(e, 'reason', None) or e}")


def _safe_path(p):
    parts = p.split("/")
    if p.startswith("/") or "\\" in p or ":" in p or any(x in ("", ".", "..") for x in parts):
        raise HubError(f"Refusing a file with an unsafe name in the repository: {p!r}")
    return parts


def resolve_revision(repo, revision):
    """The commit a branch / tag points to, so that every file comes from the same commit."""
    data, _ = _get_json(f"{endpoint()}/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}", repo)
    return data.get("sha") or revision


def list_files(repo, revision):
    """Every file of the repository at revision: [{path, size, sha256 (LFS files) or git oid (others)}]."""
    url = f"{endpoint()}/api/models/{repo}/tree/{urllib.parse.quote(revision, safe='')}?recursive=true"
    out = []
    while url:
        data, link = _get_json(url, repo)
        for e in data:
            if e.get("type") != "file":
                continue
            lfs = e.get("lfs") or {}
            out.append({"path": e["path"], "size": int(e.get("size", lfs.get("size", 0)) or 0),
                        "sha256": lfs.get("oid"),
                        # the git oid is the hash of the content only for files stored in git itself
                        "oid": None if (e.get("xetHash") and not lfs) else e.get("oid")})
        m = re.search(r'<([^>]+)>\s*;\s*rel="next"', link or "")
        url = urllib.parse.urljoin(endpoint() + "/", m.group(1)) if m else None
    return out


def _file_hash_ok(path, f):
    """The local file against the repository: sha256 for LFS files, the git blob hash for the others."""
    if f["sha256"]:
        h = hashlib.sha256()
    elif f["oid"]:
        h = hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
    else:
        return True
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest() == (f["sha256"] or f["oid"])


class HubSync:
    """Mirror the bundle folders of a model repository into a local models folder."""

    def __init__(self, repo, dest, revision=None, bundles=None, log=print):
        self.repo, rev = parse_repo(repo)
        self.revision = revision or rev or "main"
        self.dest = os.path.abspath(dest)
        self.only = set(bundles) if bundles else None
        self.log = log
        self.total = self.done = 0
        self.current = None
        self.sha = None

    def progress(self):
        return {"repo": self.repo, "revision": self.sha or self.revision, "done": self.done, "total": self.total,
                "file": self.current}

    def _manifest_path(self):
        return os.path.join(self.dest, MANIFEST)

    def _read_manifest(self):
        try:
            with open(self._manifest_path(), encoding="utf-8") as f:
                m = json.load(f)
            return m if isinstance(m, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_manifest(self, m):
        tmp = self._manifest_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(m, f, indent=1)
        os.replace(tmp, self._manifest_path())

    def run(self):
        """Download what is missing or changed. Returns the ids of the bundles mirrored."""
        os.makedirs(self.dest, exist_ok=True)
        self.sha = resolve_revision(self.repo, self.revision)
        files = list_files(self.repo, self.sha)
        bundle_dirs = {f["path"].split("/")[0] for f in files if re.fullmatch(r"[^/]+/bundle\.json", f["path"])}
        bundle_dirs = {b for b in bundle_dirs if not b.startswith(".") and (self.only is None or b in self.only)}
        if not bundle_dirs:
            raise HubError(f"'{self.repo}' has no model bundles" + (f" named {sorted(self.only)}" if self.only else "")
                           + " (folders with a bundle.json).")
        manifest = self._read_manifest()
        mine = manifest.setdefault(self.repo, {"files": {}})
        tracked = mine.setdefault("files", {})
        # a bundle folder that exists but did not come from this repository (e.g. one built on Colab) is left alone
        for b in sorted(bundle_dirs):
            if os.path.isdir(os.path.join(self.dest, b)) and not any(p.split("/")[0] == b for p in tracked):
                self.log(f"[hub] models/{b} exists and was not downloaded from {self.repo}: using the local copy")
                bundle_dirs.discard(b)
        wanted = [f for f in files if f["path"].split("/")[0] in bundle_dirs]
        for f in wanted:
            _safe_path(f["path"])
        todo = []
        for f in wanted:
            local = os.path.join(self.dest, *f["path"].split("/"))
            key = f["sha256"] or f["oid"]
            if not (os.path.isfile(local) and os.path.getsize(local) == f["size"] and tracked.get(f["path"]) == key):
                todo.append(f)
        todo.sort(key=lambda f: f["path"].endswith("/bundle.json"))   # a bundle shows up only once it is complete
        self.total = sum(f["size"] for f in todo)
        if todo:
            self.log(f"[hub] downloading {len(todo)} files ({self.total / 1e6:.0f} MB) from {self.repo} "
                     f"@ {self.sha[:10]} into {self.dest}")
        for f in todo:
            self._download(f)
            tracked[f["path"]] = f["sha256"] or f["oid"]
            self._write_manifest(manifest)
        # files this mirror downloaded earlier that the repository no longer has (renamed weights, old samples)
        current = {f["path"] for f in wanted}
        for p in [p for p in tracked if p.split("/")[0] in bundle_dirs and p not in current]:
            try:
                os.remove(os.path.join(self.dest, *_safe_path(p)))
            except OSError:
                pass
            tracked.pop(p, None)
        mine["revision"] = self.sha
        self._write_manifest(manifest)
        self.current = None
        self.log(f"[hub] {', '.join(sorted(bundle_dirs)) or 'nothing'} up to date with {self.repo} @ {self.sha[:10]}")
        return sorted(bundle_dirs)

    def _download(self, f):
        local = os.path.join(self.dest, *f["path"].split("/"))
        os.makedirs(os.path.dirname(local), exist_ok=True)
        part = local + ".part"
        url = (f"{endpoint()}/{self.repo}/resolve/{urllib.parse.quote(self.sha, safe='')}/"
               f"{urllib.parse.quote(f['path'])}")
        self.current = f["path"]
        base = self.done
        for attempt in range(5):
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have > f["size"]:
                os.remove(part)
                have = 0
            try:
                if have < f["size"] or f["size"] == 0:
                    headers = {"Range": f"bytes={have}-"} if have else {}
                    with _open(url, headers, timeout=60) as r:
                        if have and r.status != 206:      # the server ignored the range: start over
                            have = 0
                        self.done = base + have
                        with open(part, "ab" if have else "wb") as out:
                            for b in iter(lambda: r.read(CHUNK), b""):
                                out.write(b)
                                self.done += len(b)
                size = os.path.getsize(part)
                if size < f["size"]:                      # the connection dropped: the next attempt resumes
                    raise HubError(f"connection lost after {size / 1e6:.1f} of {f['size'] / 1e6:.1f} MB")
                if size != f["size"] or not _file_hash_ok(part, f):
                    os.remove(part)
                    raise HubError(f"{f['path']}: the downloaded file does not match the repository")
                os.replace(part, local)
                self.done = base + f["size"]
                return
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404):
                    raise HubError(f"{f['path']}: {endpoint()} answered {e.code}")
                err = f"HTTP {e.code}"
                if e.code == 416 and os.path.exists(part):
                    os.remove(part)
            except (urllib.error.URLError, http.client.HTTPException, OSError, HubError) as e:
                err = str(getattr(e, "reason", None) or e) or type(e).__name__
            if attempt == 4:
                raise HubError(f"Could not download {f['path']} from {self.repo}: {err}")
            self.log(f"[hub] {f['path']}: {err}; retrying")
            time.sleep(RETRY_WAIT * (attempt + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", nargs="?", help="user/name (default: \"hub\" in app.json)")
    ap.add_argument("--dest", default=os.path.join(APP_ROOT, "models"))
    ap.add_argument("--revision", default=None)
    ap.add_argument("--bundles", nargs="*", default=None, help="only these bundle folders")
    args = ap.parse_args()
    cfg = load_config()
    repo = args.repo or cfg.get("hub")
    if not repo:
        print("No model repository configured (app.json has no \"hub\"); nothing to download.")
        return
    try:
        HubSync(repo, args.dest, args.revision or (None if args.repo else cfg.get("revision")),
                args.bundles or (None if args.repo else cfg.get("bundles"))).run()
    except HubError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
