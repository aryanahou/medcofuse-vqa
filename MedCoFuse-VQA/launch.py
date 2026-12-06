#!/usr/bin/env python3
"""Start the MedCoFuse-VQA app on this computer. The double-click launchers ("Start on Windows.bat",
"Start on Mac.command", start.sh) call this file. It also works on its own, with any Python 3: double-click it, or
type  py launch.py  (Windows) /  python3 launch.py  (Mac, Linux) in a terminal in this folder. This is the way to
start the app where Windows Smart App Control blocks .bat files. If this Python is not 3.11-3.13 (the versions
PyTorch supports here), it finds one that is and runs itself with it.

    python launch.py                 # first time: install the libraries; then start the app and open the browser
    python launch.py --gpu           # NVIDIA GPU (Windows/Linux): install the CUDA build of PyTorch (~2.5 GB)
    python launch.py --reinstall     # install the libraries again
    python launch.py --setup-only    # install, don't start
    python launch.py --port 8080 ... # other options go to server.py (see python server.py --help)

The first start needs internet: it installs PyTorch (CPU build), timm and transformers into a private folder
(about 1 GB; the path is printed; delete that folder to uninstall). Later starts need no internet. The model
weights are in models/ inside this folder. Without an NVIDIA GPU everything runs on the CPU: a few seconds per answer.

Standard library only: it runs before anything is installed.
"""
import glob
import json
import os
import platform
import shutil
import socket
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = "MedCoFuseVQA"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
EXIT_NO_VENV = 3          # this Python can't make a virtual environment: the launchers then fetch one of their own
SETUP_VERSION = 1
COMPATIBLE = ((3, 11), (3, 13))


def say(*a):
    print(*a, flush=True)


def data_dir():
    if os.environ.get("MEDVQA_HOME"):
        return os.path.abspath(os.environ["MEDVQA_HOME"])
    if os.name == "nt":
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local"), APP)
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/" + APP)
    return os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "medcofuse-vqa")


def env_dir():
    return os.path.join(data_dir(), "env-py%d%d" % sys.version_info[:2])


def env_python(env):
    return os.path.join(env, "Scripts", "python.exe") if os.name == "nt" else os.path.join(env, "bin", "python")


def in_env(env):
    return os.path.normcase(os.path.abspath(sys.prefix)) == os.path.normcase(os.path.abspath(env))


def bundle_versions():
    """timm / transformers versions the model bundle was built with (they name the layers the checkpoints use)."""
    metas = []
    for p in sorted(glob.glob(os.path.join(HERE, "models", "*", "bundle.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                metas.append(json.load(f))
        except (OSError, ValueError):
            pass
    for m in reversed(metas):
        if m.get("versions"):
            return m["versions"]
    return {}


def plan(gpu):
    """(pip commands, signature) for this machine."""
    mac = sys.platform == "darwin"
    mac_intel = mac and platform.machine() == "x86_64"
    v = bundle_versions()

    def pin(name, fallback):
        ver = str(v.get(name) or "").split("+")[0]
        return f"{name}=={ver}" if ver else fallback

    if mac_intel:        # PyTorch's last build for Intel Macs is 2.2.2 (numpy 1.x, transformers 4.x)
        torch_cmd = ["torch==2.2.2", "torchvision==0.17.2", "numpy<2"]
        rest = [pin("timm", "timm>=0.9.12"), "transformers>=4.38,<4.50", "numpy<2"]
    else:
        torch_cmd = ["torch>=2.1", "torchvision"]
        if not mac:
            torch_cmd += ["--index-url", CUDA_INDEX if gpu else CPU_INDEX]
        rest = [pin("timm", "timm>=0.9.12"), pin("transformers", "transformers>=4.38"), "numpy"]
    rest += ["safetensors", "pillow>=9.1", "pydicom"]
    loose = [r for r in rest if not r.startswith(("timm==", "transformers=="))] + ["timm>=0.9.12", "transformers>=4.38"]
    sig = json.dumps([SETUP_VERSION, torch_cmd, rest, platform.machine()])
    return torch_cmd, rest, loose, sig


def pip(py, args, what):
    say(f"\n--- installing {what} ---")
    cmd = [py, "-m", "pip", "install", "--disable-pip-version-check"] + args
    return subprocess.call(cmd) == 0


def check_imports(py):
    code = ("import torch, torchvision, timm, transformers, safetensors, numpy, PIL; "
            "print('torch', torch.__version__, '| timm', timm.__version__, '| transformers', transformers.__version__, "
            "'| GPU' if torch.cuda.is_available() else '| CPU')")
    r = subprocess.run([py, "-c", code], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def setup(env, gpu, force):
    py = env_python(env)
    torch_cmd, rest, loose, sig = plan(gpu)
    marker = os.path.join(env, "medvqa-setup.json")
    if not force and os.path.isfile(marker):
        try:
            with open(marker, encoding="utf-8") as f:
                if json.load(f).get("sig") == sig:
                    return py
        except (OSError, ValueError):
            pass
    say(f"Setting up the app's Python libraries in {env}\n(first start only; needs internet; about 1 GB; "
        "it takes a few minutes)")
    pip(py, ["--upgrade", "pip"], "pip")
    ok = pip(py, torch_cmd, "PyTorch" + (" (CUDA build)" if gpu and "--index-url" in torch_cmd else ""))
    if not ok and gpu:
        say("The CUDA build could not be installed; installing the CPU build instead.")
        ok = pip(py, ["torch>=2.1", "torchvision", "--index-url", CPU_INDEX], "PyTorch (CPU build)")
    if not ok:
        sys.exit("\nCould not install PyTorch. Check the internet connection and run this again. "
                 f"(Python {platform.python_version()} on {platform.system()} {platform.machine()})")
    if not pip(py, rest, "timm, transformers and the rest"):
        say("Installing the exact versions the model was built with failed; trying the newest versions instead.")
        if not pip(py, loose, "timm, transformers and the rest (newest)"):
            sys.exit("\nCould not install the libraries. Check the internet connection and run this again.")
    ok, msg = check_imports(py)
    if not ok:
        sys.exit("\nThe libraries were installed but do not import:\n" + msg[-3000:])
    say(msg)
    with open(marker, "w", encoding="utf-8") as f:
        json.dump({"sig": sig, "python": sys.version}, f)
    return py


def make_env(env):
    if os.path.isfile(env_python(env)):
        return
    say(f"Creating a private Python environment in {env}")
    os.makedirs(os.path.dirname(env), exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "venv", env], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(env_python(env)):
        shutil.rmtree(env, ignore_errors=True)
        say((r.stdout + r.stderr).strip()[-1500:])
        say("This Python cannot create a virtual environment.")
        sys.exit(EXIT_NO_VENV)


def free_port(start):
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def usable(version):
    """A Python version PyTorch has builds for here (Intel Macs: PyTorch 2.2.2, which stops at 3.12)."""
    hi = (3, 12) if (sys.platform == "darwin" and platform.machine() == "x86_64") else COMPATIBLE[1]
    return COMPATIBLE[0] <= tuple(version[:2]) <= hi


def find_python():
    """Path of a usable Python 3.11-3.13 on this computer that can make virtual environments, or None."""
    la = os.environ.get("LOCALAPPDATA", "")
    cands = []
    if os.name == "nt":
        for m in (12, 13, 11):
            cands += [["py", f"-3.{m}"], [os.path.join(la, "Python", f"pythoncore-3.{m}-64", "python.exe")],
                      [os.path.join(la, "Programs", "Python", f"Python3{m}", "python.exe")]]
        cands += [["python"], ["python3"]]
    else:
        cands += [[f"python3.{m}"] for m in (12, 13, 11)] + [["python3"],
                  [f"/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"],
                  ["/opt/homebrew/bin/python3.12"], ["/usr/local/bin/python3.12"]]
    hi = 12 if (sys.platform == "darwin" and platform.machine() == "x86_64") else 13
    probe = ("import sys, venv, ensurepip; print(sys.executable); "
             f"sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, {hi}) else 1)")
    for c in cands:
        exe = c[0] if os.path.isabs(c[0]) else shutil.which(c[0])
        if not exe or not os.path.isfile(exe):
            continue
        try:
            r = subprocess.run([exe] + c[1:] + ["-c", probe], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        out = r.stdout.strip().splitlines()
        if r.returncode == 0 and out and os.path.isfile(out[-1]):
            return out[-1]
    return None


def double_clicked():
    """True when Windows opened a console just for this launcher (double-click): then wait before it closes."""
    if os.name != "nt" or os.environ.get("MEDVQA_LAUNCHER"):
        return False
    try:
        import ctypes
        ids = (ctypes.c_uint * 8)()
        return ctypes.windll.kernel32.GetConsoleProcessList(ids, 8) <= 2       # py.exe + python.exe, no shell
    except Exception:
        return False


def main():
    args = sys.argv[1:]
    if not usable(sys.version_info):
        say(f"This is Python {platform.python_version()}; the app needs Python 3.11-3.13. Looking for one ...")
        other = find_python()
        if not other:
            say("\nNo Python 3.11-3.13 was found on this computer. Install Python 3.12 from "
                "https://www.python.org/downloads/ (on Windows tick \"Add python.exe to PATH\"), then start again.")
            return EXIT_NO_VENV
        say(f"Using {other}\n")
        return subprocess.call([other, os.path.abspath(__file__)] + args, env={**os.environ, "MEDVQA_LAUNCHER": "1"})
    gpu = "--gpu" in args or os.environ.get("MEDVQA_GPU", "") in ("1", "true", "yes")
    force = "--reinstall" in args
    setup_only = "--setup-only" in args
    rest = [a for a in args if a not in ("--gpu", "--reinstall", "--setup-only")]
    if sys.version_info < (3, 9):
        sys.exit(f"Python {platform.python_version()} is too old; the launcher needs 3.11-3.13.")
    if not glob.glob(os.path.join(HERE, "models", "*", "bundle.json")):
        hub = None
        try:
            with open(os.path.join(HERE, "app.json"), encoding="utf-8") as f:
                hub = json.load(f).get("hub")
        except (OSError, ValueError):
            pass
        if not hub:
            sys.exit(f"\nThis folder has no model: {os.path.join(HERE, 'models')} has no models\\v7_1\\bundle.json.\n"
                     "Start the app from the MedCoFuse-VQA folder that contains models\\v7_1 (the one in the "
                     "downloaded zip), or copy that models\\v7_1 folder into this folder's models folder.")
        say("Note: models/ holds no model yet; the app will download the one named in app.json.")

    env = env_dir()
    if not in_env(env):
        make_env(env)
    py = setup(env, gpu, force)
    if setup_only:
        say("\nSet up. Start the app with the launcher (or: python launch.py).")
        return 0

    if "--port" not in rest:
        rest = ["--port", str(free_port(int(os.environ.get("PORT", 8000))))] + rest
    if "--no-browser" in rest:
        rest.remove("--no-browser")
    elif "--open" not in rest:
        rest.append("--open")
    say("\nStarting MedCoFuse-VQA. The browser opens by itself once the server runs (the model takes up to a minute "
        "to load).\nKeep this window open while you use the app; close it (or press Ctrl+C) to stop the app.\n")
    try:
        return subprocess.call([py, os.path.join(HERE, "server.py")] + rest)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    pause = double_clicked()
    try:
        code = main()
    except SystemExit as e:
        code = e.code
        if code not in (None, 0) and not isinstance(code, int):
            print(code, file=sys.stderr)
            code = 1
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    if pause:
        print("\nThe app has stopped." if not code else f"\nThe app stopped with an error (exit code {code}): see above.")
        try:
            input("Press Enter to close this window.")
        except EOFError:
            pass
    sys.exit(code or 0)
