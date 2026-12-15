# PyInstaller spec for Refract (macOS .app; Windows and Linux folder builds).
# Run through tools/packaging/build_macos.sh, build_windows.ps1 or build_linux.sh, which set:
#   REFRACT_MIN_MACOS   LSMinimumSystemVersion (the highest minos of the bundled binaries)
#   REFRACT_ICON_DIR    where make_icon.py wrote Refract.icns / Refract.ico (Linux: no icon
#                       in the executable; refract.linux_desktop installs it)
#   REFRACT_TARGET_ARCH macOS only; default: this Python's (releases: arm64 and x86_64)
import os
import sys

HERE = os.path.dirname(os.path.abspath(SPEC))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from plist import info_plist  # noqa: E402

ICONS = os.environ.get("REFRACT_ICON_DIR", os.path.join(ROOT, "build", "icons"))
MAC = sys.platform == "darwin"

# package data read at run time next to the modules (seeds, analysis defaults, guide)
datas = [
    (os.path.join(ROOT, "refract", "formats", "seed_graphs"), "refract/formats/seed_graphs"),
    (os.path.join(ROOT, "refract", "stats", "defaults.json"), "refract/stats"),
    (os.path.join(ROOT, "refract", "ui", "guide.md"), "refract/ui"),
]

# Qt parts Refract does not use (it needs QtCore, QtGui, QtWidgets, QtSvg and the
# platform, style, image-format and icon-engine plugins)
EXCLUDES = ["tkinter", "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtOpenGL",
            "PySide6.QtDBus", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner", "PySide6.QtUiTools",
            "PySide6.QtHelp", "PySide6.QtXml", "PySide6.QtConcurrent", "PySide6.QtPrintSupport",
            "pytest", "IPython", "matplotlib", "PIL", "pypdfium2"]

# Linux: Qt's X11 plugin opens libxcb-cursor at run time (dlopen, Qt 6.5 and later),
# so PyInstaller does not see it; bundle it (and, through its analysis, what it
# needs) where the build system has it: minimal systems lack it, and without
# it the X11 platform does not start.
binaries = []
if sys.platform.startswith("linux"):
    import subprocess

    ldconfig = subprocess.run(["/sbin/ldconfig", "-p"], capture_output=True, text=True, check=False).stdout
    found = [ln.split("=>")[-1].strip() for ln in ldconfig.splitlines() if ln.strip().startswith("libxcb-cursor.so.0 ")]
    if not found:
        raise SystemExit("libxcb-cursor.so.0 not found: install libxcb-cursor0 / xcb-util-cursor before building")
    binaries.append((found[0], "."))

a = Analysis(
    [os.path.join(HERE, "refract_app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=["refract.formats.pcff.skeleton_data"],
    excludes=EXCLUDES,
    noarchive=False,
)
if sys.platform.startswith("linux"):
    # Linux: leave out the system libraries every desktop has and that must match
    # the system they run on (the C++ runtime, X11, OpenGL, fontconfig, GLib,
    # D-Bus: older copies from the build system break newer graphics drivers and
    # font configurations), as AppImage's exclude list does; and the Qt plugins
    # Refract does not use (the GTK theme, which pulls in GTK; framebuffer, VNC
    # and embedded platforms). The libraries a desktop may lack (xcb-util,
    # xkbcommon, ICU, libbsd (X11 libraries need it on Debian-built systems;
    # Fedora has none), Python's own) stay in the bundle. The .deb names the
    # system ones as dependencies (make_deb.py).
    SYSTEM_LIBS = (
        "libstdc++.so", "libgcc_s.so", "libGL.so", "libGLX.so", "libGLdispatch.so", "libEGL.so",
        "libOpenGL.so", "libgbm.so", "libdrm.so", "libX11.so", "libX11-xcb.so", "libxcb.so", "libXau.so",
        "libXdmcp.so", "libXext.so", "libXrender.so", "libXfixes.so", "libXi.so", "libXrandr.so",
        "libXcursor.so", "libXinerama.so", "libXcomposite.so", "libXdamage.so", "libfontconfig.so",
        "libfreetype.so", "libharfbuzz.so", "libgraphite2.so", "libpng16.so", "libexpat.so", "libz.so",
        "libglib-2.0.so", "libgobject-2.0.so", "libgio-2.0.so", "libgmodule-2.0.so", "libgthread-2.0.so",
        "libdbus-1.so", "libsystemd.so", "libselinux.so", "libmount.so", "libblkid.so", "libcap.so",
        "libgcrypt.so", "libgpg-error.so", "liblz4.so", "libzstd.so", "liblzma.so", "libpcre.so",
        "libpcre2-8.so", "libuuid.so", "libbrotlicommon.so", "libbrotlidec.so",
        "libgtk-3.so", "libgdk-3.so", "libgdk_pixbuf-2.0.so", "libatk-1.0.so", "libatk-bridge-2.0.so",
        "libatspi.so", "libcairo.so", "libcairo-gobject.so", "libpango-1.0.so", "libpangocairo-1.0.so",
        "libpangoft2-1.0.so", "libpixman-1.so", "libepoxy.so", "libfribidi.so", "libthai.so",
        "libdatrie.so", "libjpeg.so", "libwayland-client.so", "libwayland-cursor.so", "libwayland-egl.so",
        "libQt6EglFSDeviceIntegration.so", "libQt6EglFsKmsGbmSupport.so", "libQt6EglFsKmsSupport.so")
    UNUSED_PLUGINS = ("platformthemes/libqgtk3.so", "platforms/libqeglfs.so", "platforms/libqlinuxfb.so",
                      "platforms/libqvnc.so", "platforms/libqvkkhrdisplay.so", "platforms/libqminimalegl.so",
                      "egldeviceintegrations/", "generic/")

    def _keep(entry) -> bool:
        dest = entry[0].replace(os.sep, "/")
        name = dest.rsplit("/", 1)[-1]
        if any(name == s or name.startswith(s + ".") for s in SYSTEM_LIBS):
            return False
        return not ("/plugins/" in dest and any(p in dest.split("/plugins/", 1)[1] for p in UNUSED_PLUGINS))

    a.binaries = [b for b in a.binaries if _keep(b)]
    a.datas = [d for d in a.datas if _keep(d)]

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Refract",
    console=False,
    argv_emulation=False,  # file-open events reach Qt directly (refract.ui.app)
    target_arch=os.environ.get("REFRACT_TARGET_ARCH") or None,
    icon=None if sys.platform.startswith("linux") else os.path.join(ICONS, "Refract.icns" if MAC else "Refract.ico"),
    codesign_identity=None,  # signed afterwards by build_macos.sh
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Refract", upx=False)
if MAC:
    app = BUNDLE(
        coll,
        name="Refract.app",
        icon=os.path.join(ICONS, "Refract.icns"),
        bundle_identifier=None,  # set by info_plist
        info_plist=info_plist(os.environ.get("REFRACT_MIN_MACOS", "13.0")),
    )
