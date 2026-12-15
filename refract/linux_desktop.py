"""Linux desktop integration for the current user: `Refract install-desktop`
adds Refract to the application menu, with its icon, and lists it under
"Open With" for .prism and .pzfx files; `Refract uninstall-desktop` takes
that away again. Nothing is written outside ~/.local/share (XDG_DATA_HOME),
and no default application is set: Refract only declares that it can open
the two file types (MimeType= in its desktop entry), as on macOS and Windows
(PLAN phase 7). Where another application is already the default for them,
it stays the default.

Works from the AppImage (the entry starts the AppImage, $APPIMAGE), the
unpacked folder of the .tar.gz (the Refract executable) and a Python install
(`python -m refract gui`). Run it again after moving the app.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys

from . import about

APP_ID = about.BUNDLE_ID  # org.refract.app: desktop entry, icon and mime package names
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
# (MIME type, extension, description, the type it is a kind of)
MIME_TYPES = (
    ("application/x-prism", "prism", "Prism project", "application/zip"),
    ("application/x-pzfx", "pzfx", "Prism XML project", "application/xml"),
)


def data_home() -> str:
    return os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")


def command() -> list[str]:
    """How the desktop entry starts Refract."""
    appimage = os.environ.get("APPIMAGE")
    if appimage and os.path.isfile(appimage):
        return [appimage]
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, "-m", "refract", "gui"]


def desktop_entry(exec_args: list[str], icon: str = APP_ID) -> str:
    def quote(a: str) -> str:  # desktop entry Exec quoting: double quotes, \ " ` $ escaped
        if all(c.isalnum() or c in "/._-+" for c in a):
            return a
        return '"' + "".join("\\" + c if c in '\\"`$' else c for c in a) + '"'
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        f"Name={about.APP_NAME}",
        "GenericName=Graphs and Statistics",
        f"Comment={about.SUMMARY}",
        f"Exec={' '.join(quote(a) for a in exec_args)} %f",
        f"Icon={icon}",
        "Terminal=false",
        "Categories=Science;Math;DataVisualization;",
        "Keywords=graph;plot;statistics;ANOVA;regression;prism;pzfx;",
        f"MimeType={''.join(m + ';' for m, *_ in MIME_TYPES)}",
        f"StartupWMClass={about.APP_NAME}",
        "",
    ])


def mime_package() -> str:
    types = "".join(
        f'  <mime-type type="{m}">\n'
        f"    <comment>{desc}</comment>\n"
        f'    <sub-class-of type="{parent}"/>\n'
        f'    <glob pattern="*.{ext}"/>\n'
        f"  </mime-type>\n" for m, ext, desc, parent in MIME_TYPES)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">\n'
            f"{types}</mime-info>\n")


def _paths(root: str) -> dict[str, str]:
    return {
        "desktop": os.path.join(root, "applications", f"{APP_ID}.desktop"),
        "mime": os.path.join(root, "mime", "packages", f"{APP_ID}.xml"),
        **{f"icon{n}": os.path.join(root, "icons", "hicolor", f"{n}x{n}", "apps", f"{APP_ID}.png")
           for n in ICON_SIZES},
    }


def _refresh(root: str) -> None:
    """Rebuild the caches desktops read (each tool is optional)."""
    for tool, arg in (("update-mime-database", os.path.join(root, "mime")),
                      ("update-desktop-database", os.path.join(root, "applications")),
                      ("gtk-update-icon-cache", os.path.join(root, "icons", "hicolor"))):
        if shutil.which(tool) and os.path.isdir(arg):
            extra = ["-q", "-t", "-f"] if tool == "gtk-update-icon-cache" else []
            r = subprocess.run([tool, *extra, arg], check=False, capture_output=True, text=True)
            if r.returncode:
                print(f"warning: {tool} failed: {r.stderr.strip()[:300]}")


def install(root: str | None = None, exec_args: list[str] | None = None, refresh: bool = True) -> list[str]:
    """Write the desktop entry, icons and MIME types under root (a share
    directory: ~/.local/share, or usr/share of the .deb, make_deb.py)."""
    root = root or data_home()
    p = _paths(root)
    from .render import qt

    qt.ensure_app()  # offscreen: paints the icon without a display
    from .ui import app_icon

    for n in ICON_SIZES:
        os.makedirs(os.path.dirname(p[f"icon{n}"]), exist_ok=True)
        if not app_icon.image(n).save(p[f"icon{n}"]):
            raise OSError(f"could not write {p[f'icon{n}']}")
    for key, text in (("mime", mime_package()), ("desktop", desktop_entry(exec_args or command()))):
        os.makedirs(os.path.dirname(p[key]), exist_ok=True)
        with open(p[key], "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    if refresh:
        _refresh(root)
    return list(p.values())


def uninstall(root: str | None = None) -> list[str]:
    root = root or data_home()
    removed = []
    for path in _paths(root).values():
        if os.path.exists(path):
            os.remove(path)
            removed.append(path)
    _refresh(root)
    return removed


def main(action: str) -> int:
    if not sys.platform.startswith("linux"):
        print(f"{action}: Linux only (macOS and Windows packages register Refract when installed)")
        return 2
    if action == "install-desktop":
        install()
        print(f"{about.APP_NAME} added to the application menu and to Open With for .prism and .pzfx")
        print("start command:", shlex.join(command()))
    else:
        removed = uninstall()
        print(f"removed {len(removed)} files" if removed else "nothing to remove")
    return 0
