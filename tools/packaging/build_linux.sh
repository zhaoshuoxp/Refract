#!/bin/bash
# Build Refract for Linux (x86_64 or aarch64, this machine's): the PyInstaller
# folder build, its self-test, and two packages in dist/, each carrying the
# license and Refract's source code (GPL-3.0, collect_licenses.py):
#   refract_<version>_<amd64|arm64>.deb       Debian, Ubuntu, UOS, Kylin... (make_deb.py)
#   Refract-<version>-linux-<arch>.AppImage   one file for any distribution (needs appimagetool)
#
#   tools/packaging/build_linux.sh
#
# The build runs in .venv-build (only the runtime dependencies and PyInstaller),
# created with uv when missing (or set REFRACT_PYTHON to a Python 3.12 that has them;
# it must have a shared libpython, as uv's Pythons do). The packages need the glibc
# of the build system or newer, and of the Qt wheels: the release is built in the
# manylinux_2_28 container (x86_64) and on Ubuntu 20.04 (aarch64) with Qt 6.8 LTS, whose wheels need glibc
# 2.28 (x86_64) and 2.31 (aarch64); later PySide6 wheels need 2.34 / 2.39.
#   REFRACT_PYSIDE6      PySide6-Essentials version for a new .venv-build (default: latest)
#   REFRACT_BUILD_DIR    where the app is built (default build/linux)
#   REFRACT_APPIMAGETOOL appimagetool (an AppImage itself; default: appimagetool on PATH).
#                        Missing: no AppImage, only the .deb.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [ -n "${REFRACT_PYTHON:-}" ]; then
  PY="$REFRACT_PYTHON"
  PYI=("$PY" -m PyInstaller)
else
  VENV="$ROOT/.venv-build"
  PY="$VENV/bin/python"
  if [ ! -x "$PY" ]; then
    uv venv -q --python 3.12 "$VENV"
    uv pip install -q --python "$PY" numpy scipy "PySide6-Essentials${REFRACT_PYSIDE6:+==$REFRACT_PYSIDE6}" "pyinstaller>=6.10"
  fi
  PYI=("$VENV/bin/pyinstaller")
fi
VERSION="$("$PY" -c 'import refract; print(refract.__version__)')"
ARCH="$(uname -m)"
BUILD="${REFRACT_BUILD_DIR:-$ROOT/build/linux}"
DIST="$ROOT/dist"
NAME="Refract-$VERSION-linux-$ARCH"
mkdir -p "$BUILD" "$DIST"
export QT_QPA_PLATFORM=offscreen  # icons and self-test need no display

echo "== icons"
"$PY" tools/packaging/make_icon.py "$BUILD/icons"

echo "== pyinstaller"
REFRACT_ICON_DIR="$BUILD/icons" "${PYI[@]}" --noconfirm --clean --log-level WARN \
  --workpath "$BUILD/work" --distpath "$BUILD/dist" tools/packaging/refract.spec
APP="$BUILD/dist/Refract"
# debug symbols of the interpreter (some Python builds keep them: 25 MB)
if command -v strip >/dev/null; then strip --strip-debug "$APP"/_internal/libpython3*.so* 2>/dev/null || true; fi

echo "== licenses"
"$PY" tools/packaging/collect_licenses.py "$APP/LICENSES"
LIC="$APP/LICENSES"
cp "$LIC/NOTICE.txt" "$APP/README.txt"
cat >> "$APP/README.txt" <<EOF

--------------------------------------------------------------------------
Running Refract on Linux

Installed from the .deb, Refract is in the application menu and in "Open
With" for .prism and .pzfx files; from a terminal: refract [FILE], and
refract selftest checks the installation.

The AppImage: chmod +x, then run it. Its commands:
  ./Refract-*.AppImage install-desktop     add Refract to the application menu
                                           and to "Open With" (your account only;
                                           run again after moving the file)
  ./Refract-*.AppImage uninstall-desktop   remove that again
  ./Refract-*.AppImage selftest            check it
EOF
cp "$LIC/Refract/LICENSE.txt" "$APP/LICENSE.txt"  # GPL-3.0: license and source beside the app
cp "$LIC/Refract/refract-$VERSION-source.tar.gz" "$APP/"

echo "== self-test"
"$APP/Refract" selftest --keep "$BUILD/selftest"

echo "== exported scripts run with the app"
rm -rf "$BUILD/scripts"
"$APP/Refract" export-scripts "$BUILD/selftest/selftest.prism" "$BUILD/scripts"
for d in "$BUILD"/scripts/*/; do
  for s in analyses.py graphs.py; do
    code=0
    out=$("$APP/Refract" run "$d$s" 2>&1) || code=$?
    echo "$out"
    if [ "$code" -ne 0 ] || echo "$out" | grep -q DIFFERENT; then echo "error: $d$s exited $code"; exit 1; fi
  done
done

if command -v xvfb-run >/dev/null; then
  echo "== window on X11 (xvfb)"
  # the app must still be running after 10 s: the X11 platform plugin and its
  # libraries load, and the main window opens
  set +e
  QT_QPA_PLATFORM=xcb QT_DEBUG_PLUGINS=0 xvfb-run -a timeout 10 "$APP/Refract"
  rc=$?
  set -e
  if [ "$rc" != 124 ]; then echo "the app quit on X11 (exit $rc)"; exit 1; fi
  echo "  ok, still running after 10 s"
fi

echo "== deb"
"$PY" tools/packaging/make_deb.py "$APP" "$DIST"

TOOL="${REFRACT_APPIMAGETOOL:-$(command -v appimagetool || true)}"
if [ -n "$TOOL" ]; then
  echo "== AppImage"
  AD="$BUILD/AppDir"
  rm -rf "$AD" && mkdir -p "$AD/usr/lib"
  cp -a "$APP" "$AD/usr/lib/refract"
  cat > "$AD/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/refract/Refract" "$@"
EOF
  chmod +x "$AD/AppRun"
  "$PY" -c 'import sys; sys.path.insert(0, "."); from refract import linux_desktop as d; print(d.desktop_entry(["Refract"]), end="")' \
    > "$AD/org.refract.app.desktop"
  "$PY" -c 'import sys; from PySide6.QtCore import Qt; from PySide6.QtGui import QImage; QImage(sys.argv[1]).scaled(256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation).save(sys.argv[2])' \
    "$BUILD/icons/Refract.png" "$AD/org.refract.app.png"
  cp "$AD/org.refract.app.png" "$AD/.DirIcon"
  IMG="$DIST/$NAME.AppImage"
  rm -f "$IMG"
  ARCH="$ARCH" APPIMAGE_EXTRACT_AND_RUN=1 "$TOOL" --no-appstream "$AD" "$IMG"
  echo "== AppImage self-test"
  APPIMAGE_EXTRACT_AND_RUN=1 "$IMG" selftest --keep "$BUILD/selftest-appimage"
fi
du -sh "$APP" "$DIST"/*"$VERSION"*
echo "built:" "$DIST"/*"$VERSION"*
