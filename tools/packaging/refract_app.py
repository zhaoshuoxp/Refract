"""Entry point of the packaged app. Without arguments, or with a file to open,
it starts the desktop app; with a command-line command (`selftest`,
`inspect`, `--version`, ...) it runs that, so the bundle can check itself:

  Refract.app/Contents/MacOS/Refract selftest
"""

import sys

COMMANDS = {"inspect", "verify", "export", "diff", "anonymize", "selftest", "export-scripts", "run", "install-desktop", "uninstall-desktop", "gui", "--version", "-h", "--help"}


def _restore_library_path() -> None:
    """Linux: PyInstaller's launcher points LD_LIBRARY_PATH at the bundled
    libraries, which programs this app starts (a browser for Help links, the
    desktop-database tools of install-desktop) would inherit and load in
    place of their own system's. The app itself has already been loaded, so
    the original value (or none) is put back for them."""
    if not (sys.platform.startswith("linux") and getattr(sys, "frozen", False)):
        return
    import os

    orig = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
    if orig is not None:
        os.environ["LD_LIBRARY_PATH"] = orig
    else:
        os.environ.pop("LD_LIBRARY_PATH", None)


def main() -> int:
    _restore_library_path()
    args = sys.argv[1:]
    if args and args[0] in COMMANDS:
        from refract.cli import main as cli

        return cli(args)
    from refract.ui.app import main as gui

    return gui(args)


if __name__ == "__main__":
    raise SystemExit(main())
