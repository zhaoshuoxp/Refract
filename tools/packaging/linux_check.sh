#!/bin/bash
# Check the Linux packages on a distribution, as root in a fresh container of it,
# with the packages (dist/) and this repository at the current folder:
#
#   docker run --rm -v "$PWD:/w" -w /w debian:12 tools/packaging/linux_check.sh
#
# Where apt is the package manager the .deb is installed with apt, so its
# dependencies are checked against the distribution's packages; everywhere the
# AppImage runs. Each one runs the self-test, opens the main window on a virtual
# X11 display (it must still be running after 10 s) and registers the desktop
# entry and file types.
set -euo pipefail

ARCH="$(uname -m)"
IMG="$(ls dist/Refract-*-linux-"$ARCH".AppImage)"
export LANG=C.UTF-8

diagnose() {  # what the X11 plugin of this app cannot load
  local app="$1" dir
  set +e
  if [ "${app%.AppImage}" != "$app" ]; then
    (cd /tmp && "$OLDPWD/$app" --appimage-extract >/dev/null)
    dir=/tmp/squashfs-root/usr/lib/refract/_internal
  else
    dir="$(dirname "$(readlink -f "$(command -v "$app")")")/_internal"
  fi
  echo "-- libraries the X11 plugin needs that are not found:"
  LD_LIBRARY_PATH="$dir" ldd "$dir/PySide6/Qt/plugins/platforms/libqxcb.so" | grep "not found" || echo "(none)"
  LD_LIBRARY_PATH="$dir" ldd "$dir/PySide6/Qt/lib/libQt6XcbQpa.so.6" | grep "not found" || true
  ls "$dir" | grep -i xcb || true
  QT_DEBUG_PLUGINS=1 QT_QPA_PLATFORM=xcb xvfb-run -a timeout 10 "$app" 2>&1 | grep -iE "cannot|error|not found|failed" | head -20 || true
}

window() {  # the app keeps running on X11 for 10 s
  set +e
  QT_QPA_PLATFORM=xcb xvfb-run -a timeout 10 "$@"
  local rc=$?
  set -e
  if [ "$rc" != 124 ]; then
    echo "FAIL: $* quit on X11 (exit $rc)"
    diagnose "$1"
    exit 1
  fi
  echo "ok: window stays open"
}

if command -v apt-get >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends xvfb xauth shared-mime-info desktop-file-utils \
    ca-certificates >/dev/null
  DEB="$(ls dist/refract_*_"$(dpkg --print-architecture)".deb)"
  echo "== install $DEB"
  apt-get install -y -q --no-install-recommends "./$DEB" | tail -3
  refract selftest
  window refract
  desktop-file-validate /usr/share/applications/org.refract.app.desktop
  grep "application/x-p" /usr/share/mime/globs2
  apt-get remove -y -qq refract >/dev/null
  test ! -e /opt/refract && echo "ok: removed"
  # the AppImage needs what the .deb pulled in; put the libraries back
  apt-get install -y -qq --no-install-recommends libgl1 libegl1 libfontconfig1 libx11-xcb1 \
    libdbus-1-3 "$(apt-cache show libglib2.0-0t64 >/dev/null 2>&1 && echo libglib2.0-0t64 || echo libglib2.0-0)" >/dev/null
elif command -v dnf >/dev/null; then
  dnf install -y -q mesa-libGL mesa-libEGL fontconfig liberation-sans-fonts libX11-xcb dbus-libs glib2 \
    xorg-x11-server-Xvfb xorg-x11-xauth desktop-file-utils shared-mime-info which findutils >/dev/null
else
  pacman -Sy --noconfirm --needed -q libglvnd mesa fontconfig ttf-liberation libx11 dbus glib2 \
    xorg-server-xvfb xorg-xauth desktop-file-utils shared-mime-info which >/dev/null
fi

echo "== $IMG"
chmod +x "$IMG"
export APPIMAGE_EXTRACT_AND_RUN=1
"$IMG" selftest
window "$IMG"
export HOME="$(mktemp -d)"
"$IMG" install-desktop | tee /tmp/out.txt
if grep -q "warning:" /tmp/out.txt; then exit 1; fi
grep "^Exec=.*AppImage" "$HOME/.local/share/applications/org.refract.app.desktop"
grep "application/x-p" "$HOME/.local/share/mime/globs2"
"$IMG" uninstall-desktop
echo "all checks passed"
