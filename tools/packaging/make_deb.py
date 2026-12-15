"""Make the Debian package (refract_<version>_<arch>.deb) from the Linux folder
build, for Debian, Ubuntu and the systems built on them (UOS, Kylin, Deepin,
Mint...). Written here in Python (an ar archive of debian-binary,
control.tar.xz and data.tar.xz), so it builds anywhere, without dpkg.

  python tools/packaging/make_deb.py APP_DIR OUT_DIR [--arch amd64|arm64]

Installs:
  /opt/refract/                    the app folder (Refract, _internal/, LICENSES/)
  /usr/bin/refract                 -> /opt/refract/Refract
  /usr/share/applications/org.refract.app.desktop, icons (hicolor), MIME types
  /usr/share/doc/refract/copyright
The system's own triggers (shared-mime-info, desktop-file-utils, the icon
cache) pick up the menu entry and file types, so there are no maintainer
scripts. Refract is listed for .prism and .pzfx files ("Open With") and set
as nobody's default (refract.linux_desktop). Depends: the system libraries
the bundle leaves out (refract.spec), and the glibc its binaries need.
"""

from __future__ import annotations

import argparse
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from refract import about

PACKAGE = "refract"
# Debian package names of the libraries refract.spec leaves out of the bundle
DEPENDS = ("libstdc++6", "libgcc-s1 | libgcc1", "zlib1g", "libexpat1", "liblzma5", "libuuid1",
           "libgl1", "libegl1", "libfontconfig1", "libfreetype6", "libx11-6", "libx11-xcb1", "libxcb1",
           "libglib2.0-0 | libglib2.0-0t64", "libdbus-1-3")
RECOMMENDS = ("fonts-liberation | fonts-liberation2", "xkb-data")
DEB_ARCH = {"x86_64": "amd64", "aarch64": "arm64", "arm64": "arm64", "amd64": "amd64"}


def min_glibc(app: str) -> str:
    """The newest GLIBC_x.y symbol version any binary of the bundle needs."""
    best = (2, 17)
    if not shutil.which("objdump"):
        return "2.28"
    for d, _, files in os.walk(app):
        for f in files:
            path = os.path.join(d, f)
            if os.path.islink(path) or not (f.endswith(".so") or ".so." in f or os.access(path, os.X_OK)):
                continue
            with open(path, "rb") as fh:
                if fh.read(4) != b"\x7fELF":
                    continue
            out = subprocess.run(["objdump", "-T", path], capture_output=True, text=True, check=False).stdout
            for m in re.findall(r"GLIBC_(\d+)\.(\d+)", out):
                best = max(best, (int(m[0]), int(m[1])))
    return f"{best[0]}.{best[1]}"


def control(arch: str, size_kib: int, glibc: str) -> str:
    deps = ", ".join((f"libc6 (>= {glibc})",) + DEPENDS)
    return (f"Package: {PACKAGE}\n"
            f"Version: {about.VERSION}\n"
            f"Architecture: {arch}\n"
            "Maintainer: Refract authors <16458522+zhaoshuoxp@users.noreply.github.com>\n"
            f"Installed-Size: {size_kib}\n"
            f"Depends: {deps}\n"
            f"Recommends: {', '.join(RECOMMENDS)}\n"
            "Section: science\n"
            "Priority: optional\n"
            "Homepage: https://github.com/zhaoshuoxp/Refract\n"
            f"Description: {about.SUMMARY.split('.')[0]}\n"
            " Refract is a free desktop app for scientific graphs and statistics: data\n"
            " tables, 100 graph types edited on the canvas, and 49 analyses (t tests,\n"
            " ANOVA, regression, curve fitting, survival, PCA, clustering...). It opens\n"
            " and saves .prism and .pzfx project files.\n"
            " .\n"
            f" {about.NOTICE.split('. ')[0]}.\n")


def copyright_file() -> str:
    return ("Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/\n"
            "Upstream-Name: Refract\n"
            "Source: https://github.com/zhaoshuoxp/Refract\n\n"
            "Files: *\n"
            f"Copyright: {about.COPYRIGHT.replace('Copyright © ', '')}\n"
            "License: GPL-3.0-or-later\n"
            "Comment: The bundled components (Python, Qt and PySide6, NumPy, SciPy) and\n"
            " their licenses are listed in /opt/refract/LICENSES; Refract's complete\n"
            " source code is in /opt/refract/LICENSES/Refract.\n\n"
            "License: GPL-3.0-or-later\n"
            " On Debian systems, the full text of the GNU General Public License\n"
            " version 3 can be found in /usr/share/common-licenses/GPL-3.\n")


def _root_owned(t: tarfile.TarInfo) -> tarfile.TarInfo:
    t.uid = t.gid = 0
    t.uname = t.gname = "root"
    if t.isdir():
        t.mode = 0o755
    elif t.isfile():  # executable: as built, and the app itself (no exec bit when built on Windows)
        t.mode = 0o755 if t.mode & 0o111 or t.name == f"./opt/{PACKAGE}/Refract" else 0o644
    return t


def _tar_xz(src: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", format=tarfile.GNU_FORMAT) as tar:
        tar.add(src, arcname=".", filter=_root_owned)
    return buf.getvalue()


def _ar(members: list[tuple[str, bytes]]) -> bytes:
    out = [b"!<arch>\n"]
    now = int(time.time())
    for name, data in members:
        out.append(f"{name:<16}{now:<12}{0:<6}{0:<6}{0o100644:<8o}{len(data):<10}`\n".encode())
        out.append(data + (b"\n" if len(data) % 2 else b""))
    return b"".join(out)


def build(app: str, out_dir: str, arch: str) -> str:
    from refract import linux_desktop

    work = tempfile.mkdtemp(prefix="refract-deb-")
    try:
        data = os.path.join(work, "data")
        opt = os.path.join(data, "opt", PACKAGE)
        shutil.copytree(app, opt, symlinks=True)
        os.makedirs(os.path.join(data, "usr", "bin"))
        os.symlink(f"/opt/{PACKAGE}/Refract", os.path.join(data, "usr", "bin", PACKAGE))
        share = os.path.join(data, "usr", "share")
        linux_desktop.install(share, [PACKAGE], refresh=False)
        doc = os.path.join(share, "doc", PACKAGE)
        os.makedirs(doc)
        with open(os.path.join(doc, "copyright"), "w", encoding="utf-8", newline="\n") as f:
            f.write(copyright_file())
        size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(data) for f in fs
                   if not os.path.islink(os.path.join(d, f)))
        glibc = min_glibc(opt)
        ctl = os.path.join(work, "control")
        os.makedirs(ctl)
        with open(os.path.join(ctl, "control"), "w", encoding="utf-8", newline="\n") as f:
            f.write(control(arch, (size + 1023) // 1024, glibc))
        os.makedirs(out_dir, exist_ok=True)
        deb = os.path.join(out_dir, f"{PACKAGE}_{about.VERSION}_{arch}.deb")
        with open(deb, "wb") as f:
            f.write(_ar([("debian-binary", b"2.0\n"), ("control.tar.xz", _tar_xz(ctl)),
                         ("data.tar.xz", _tar_xz(data))]))
        print(f"{deb}: glibc >= {glibc}, {size / 1e6:.0f} MB installed")
        return deb
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("app")
    ap.add_argument("out")
    ap.add_argument("--arch", default=DEB_ARCH.get(platform.machine(), platform.machine()))
    a = ap.parse_args()
    build(os.path.abspath(a.app), os.path.abspath(a.out), DEB_ARCH.get(a.arch, a.arch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
