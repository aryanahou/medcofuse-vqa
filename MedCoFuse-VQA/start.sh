#!/bin/sh
# The following function was generated with the help of Claude
# MedCoFuse-VQA on Mac or Linux:  sh start.sh   (on a Mac you can also double-click "Start on Mac.command")
# The first start installs the Python libraries it needs (internet, about 1 GB, a few minutes). Later starts are quick.
cd "$(dirname "$0")" || exit 1
if [ ! -f launch.py ]; then
  echo "Start this from the unzipped MedCoFuse-VQA folder (unzip the whole zip file first)."
  exit 1
fi

pause_exit() {
  if [ -t 0 ]; then printf '\nPress Enter to close.'; read -r _; fi
  exit "$1"
}
ok_python() {
  "$1" -c 'import sys, venv, ensurepip; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)' >/dev/null 2>&1
}

# 1) a Python 3.11-3.13 that is already installed
candidates="python3.12 python3.13 python3.11 python3 python"
[ "$MEDVQA_USE_UV" = 1 ] && candidates=""          # MEDVQA_USE_UV=1: always use the private Python
for c in $candidates; do
  p=$(command -v "$c" 2>/dev/null) || continue
  # macOS: /usr/bin/python3 is only a stub that asks to install Apple's developer tools; skip it unless they are there
  if [ "$(uname)" = Darwin ] && [ "$p" = /usr/bin/python3 ] && ! xcode-select -p >/dev/null 2>&1; then continue; fi
  if ok_python "$p"; then
    "$p" launch.py "$@"
    code=$?
    [ "$code" -eq 3 ] || pause_exit "$code"
    break
  fi
done

# 2) none (or it can't make a virtual environment): a private Python 3.12, fetched with uv (github.com/astral-sh/uv)
case "$(uname)" in
  Darwin) home="$HOME/Library/Application Support/MedCoFuseVQA"; os=apple-darwin ;;
  *)      home="${XDG_DATA_HOME:-$HOME/.local/share}/medcofuse-vqa"; os=unknown-linux-gnu ;;
esac
[ -n "$MEDVQA_HOME" ] && home="$MEDVQA_HOME"
case "$(uname -m)" in arm64|aarch64) arch=aarch64 ;; *) arch=x86_64 ;; esac
uv=$(command -v uv 2>/dev/null)
[ -z "$uv" ] && [ -x "$home/uv/uv" ] && uv="$home/uv/uv"
if [ -z "$uv" ]; then
  echo "Python 3.11-3.13 was not found. Downloading a private copy of Python (about 50 MB) into $home ..."
  mkdir -p "$home/uv" || pause_exit 1
  url="https://github.com/astral-sh/uv/releases/latest/download/uv-$arch-$os.tar.gz"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" | tar xz -C "$home/uv" --strip-components 1
  else
    wget -qO- "$url" | tar xz -C "$home/uv" --strip-components 1
  fi
  if [ ! -x "$home/uv/uv" ]; then
    echo "The download failed. Install Python 3.12 (python.org) and run this again."
    pause_exit 1
  fi
  uv="$home/uv/uv"
fi
UV_PYTHON_INSTALL_DIR="$home/python" "$uv" run --no-project --python-preference only-managed --python 3.12 launch.py "$@"
pause_exit $?
