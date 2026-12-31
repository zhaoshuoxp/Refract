#!/bin/bash
# The Linux release build, run as root in a container with the oldest glibc the
# package supports, with the repository at the current folder:
#
#   docker run --rm -v "$PWD:/src" -w /src -e REFRACT_PYSIDE6=6.8.3 \
#     quay.io/pypa/manylinux_2_28_x86_64 tools/packaging/linux_container_build.sh
#   docker run --rm -v "$PWD:/src" -w /src -e REFRACT_PYSIDE6=6.8.0.2 \
#     ubuntu:20.04 tools/packaging/linux_container_build.sh         (on arm64)
#
# x86_64: manylinux_2_28 (AlmaLinux 8, glibc 2.28); arm64: Ubuntu 20.04 (glibc 2.31),
# as the arm64 Qt 6.8 wheels need 2.31.
# Installs the system libraries Qt needs (so PyInstaller finds and bundles the
# ones a desktop may lack), Python 3.12 with uv (a shared libpython, which
# PyInstaller needs), runs the test suite with the pinned Qt, downloads the
# pinned appimagetool and runs build_linux.sh. REFRACT_PYSIDE6: the Qt 6.8 LTS
# wheels that run on glibc 2.28 (x86_64: 6.8.3) and 2.31 (aarch64: 6.8.0.2).
set -euo pipefail

ARCH="$(uname -m)"
if command -v dnf >/dev/null; then
  dnf install -y -q epel-release >/dev/null 2>&1 || true
  dnf install -y -q --setopt=strict=0 mesa-libGL mesa-libEGL fontconfig freetype libxkbcommon \
    libxkbcommon-x11 dbus-libs glib2 libX11 libX11-xcb libxcb xcb-util xcb-util-image xcb-util-keysyms \
    xcb-util-renderutil xcb-util-wm xcb-util-cursor liberation-sans-fonts binutils which \
    xorg-x11-server-Xvfb xorg-x11-xauth file >/dev/null
  /opt/python/cp312-cp312/bin/python -m pip install -q --root-user-action=ignore uv
  UV=/opt/python/cp312-cp312/bin/uv
else
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends libgl1 libegl1 libfontconfig1 libfreetype6 libxkbcommon0 \
    libxkbcommon-x11-0 libdbus-1-3 libglib2.0-0 libx11-6 libx11-xcb1 libxcb1 libxcb-cursor0 libxcb-icccm4 \
    libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-randr0 libxcb-xfixes0 \
    libxcb-xinerama0 libxcb-xkb1 libxcb-shm0 libxcb-sync1 libxcb-glx0 fonts-liberation binutils curl \
    ca-certificates git xvfb xauth python3-venv file >/dev/null
  python3 -m venv /opt/uv-venv
  /opt/uv-venv/bin/pip install -q uv
  UV=/opt/uv-venv/bin/uv
fi
git config --global --add safe.directory "$PWD"  # the checkout belongs to the runner's user, not root
export UV_PYTHON_INSTALL_DIR=/opt/uv-python
"$UV" python install -q 3.12
PYSIDE="PySide6-Essentials${REFRACT_PYSIDE6:+==$REFRACT_PYSIDE6}"

echo "== test suite ($PYSIDE)"
rm -rf /tmp/venv-test
"$UV" venv -q --python 3.12 /tmp/venv-test
"$UV" pip install -q --python /tmp/venv-test/bin/python -e ".[dev]" "$PYSIDE"
export QT_QPA_PLATFORM=offscreen
/tmp/venv-test/bin/python -m pytest -q -p no:cacheprovider || {
  status=$?
  if [ "$status" -ge 128 ]; then  # a crash: Python only names the line, so run again under gdb for Qt's own stack
    echo "== crashed ($status): once more under gdb"
    if command -v dnf >/dev/null; then dnf install -y -q gdb >/dev/null; else apt-get install -y -qq gdb >/dev/null; fi
    gdb -batch -ex "handle SIGPIPE nostop noprint" -ex run -ex "bt 60" -ex "info sharedlibrary" \
      --args /tmp/venv-test/bin/python -m pytest -q -x -p no:cacheprovider -p no:faulthandler 2>&1 | tail -250 || true
  fi
  exit "$status"
}

echo "== build venv"
rm -rf .venv-build
"$UV" venv -q --python 3.12 .venv-build
"$UV" pip install -q --python .venv-build/bin/python numpy scipy "$PYSIDE" "pyinstaller>=6.10"

echo "== appimagetool"
case "$ARCH" in
  x86_64) SUM=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0 ;;
  aarch64) SUM=f0837e7448a0c1e4e650a93bb3e85802546e60654ef287576f46c71c126a9158 ;;
esac
curl -fsSL -o /tmp/appimagetool \
  "https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-$ARCH.AppImage"
echo "$SUM  /tmp/appimagetool" | sha256sum -c
chmod +x /tmp/appimagetool

REFRACT_APPIMAGETOOL=/tmp/appimagetool REFRACT_BUILD_DIR=/tmp/refract-build tools/packaging/build_linux.sh
rm -rf .venv-build
