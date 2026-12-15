#!/bin/bash
# The Linux release build, run as root in a manylinux_2_28 container (AlmaLinux 8,
# glibc 2.28) of the target architecture, with the repository at the current folder:
#
#   docker run --rm -v "$PWD:/src" -w /src -e REFRACT_PYSIDE6=6.8.3 \
#     quay.io/pypa/manylinux_2_28_x86_64 tools/packaging/linux_container_build.sh
#
# Installs the system libraries Qt needs (so PyInstaller finds and bundles the
# ones a desktop may lack), Python 3.12 with uv (a shared libpython, which
# PyInstaller needs), runs the test suite with the pinned Qt, downloads the
# pinned appimagetool and runs build_linux.sh. REFRACT_PYSIDE6: the Qt 6.8 LTS
# wheels that run on glibc 2.28 (x86_64: 6.8.3) and 2.31 (aarch64: 6.8.0.2).
set -euo pipefail

ARCH="$(uname -m)"
dnf install -y -q epel-release >/dev/null 2>&1 || true
dnf install -y -q --setopt=strict=0 mesa-libGL mesa-libEGL fontconfig freetype libxkbcommon \
  libxkbcommon-x11 dbus-libs glib2 libX11 libX11-xcb libxcb xcb-util xcb-util-image xcb-util-keysyms \
  xcb-util-renderutil xcb-util-wm xcb-util-cursor liberation-sans-fonts binutils which \
  xorg-x11-server-Xvfb xorg-x11-xauth >/dev/null

/opt/python/cp312-cp312/bin/python -m pip install -q --root-user-action=ignore uv
UV=/opt/python/cp312-cp312/bin/uv
export UV_PYTHON_INSTALL_DIR=/opt/uv-python
"$UV" python install -q 3.12
PYSIDE="PySide6-Essentials${REFRACT_PYSIDE6:+==$REFRACT_PYSIDE6}"

echo "== test suite ($PYSIDE)"
rm -rf /tmp/venv-test
"$UV" venv -q --python 3.12 /tmp/venv-test
"$UV" pip install -q --python /tmp/venv-test/bin/python -e ".[dev]" "$PYSIDE"
QT_QPA_PLATFORM=offscreen /tmp/venv-test/bin/python -m pytest -q -p no:cacheprovider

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
