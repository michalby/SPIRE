# PyInstaller spec: one folder with the SPIRE app (``spire-gui``, windowed) and the ``spire`` command line.
#
#   maturin develop --release -E gui,continuous      # the Rust kernels must be built first
#   pyinstaller packaging/spire.spec --noconfirm      # -> dist/SPIRE/ (and dist/SPIRE.app on macOS)
#
# Replaces the precompiled Windows binaries of the C++ SPIRE (PORTING_PLAN.md §10, M8).
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821 (SPECPATH is defined by PyInstaller)
ICON = str(ROOT / "python/spire/gui/resources/icon.ico")

datas = collect_data_files("spire", includes=["gui/resources/*", "py.typed"])
datas += [(str(ROOT / "global_settings.conf"), "."), (str(ROOT / "licenses"), "licenses")]
# lazily imported modules (engines, measurements, CLI commands) and the optional continuous-engine stack
hidden = collect_submodules("spire") + collect_submodules("skimage.measure") + ["trimesh", "fast_simplification"]
excludes = ["tkinter", "matplotlib", "IPython", "pytest", "PyQt5", "PyQt6", "PySide2"]


def analysis(script):
    return Analysis(  # noqa: F821
        [str(ROOT / "packaging" / script)], pathex=[str(ROOT / "python")], datas=datas,
        hiddenimports=hidden, excludes=excludes, noarchive=False)


gui = analysis("spire_gui_entry.py")
cli = analysis("spire_cli_entry.py")

gui_exe = EXE(  # noqa: F821
    PYZ(gui.pure), gui.scripts, [], exclude_binaries=True, name="spire-gui", console=False, icon=ICON,  # noqa: F821
    upx=False)
cli_exe = EXE(  # noqa: F821
    PYZ(cli.pure), cli.scripts, [], exclude_binaries=True, name="spire", console=True, upx=False)  # noqa: F821

coll = COLLECT(  # noqa: F821
    gui_exe, gui.binaries, gui.datas, cli_exe, cli.binaries, cli.datas, upx=False, name="SPIRE")

if sys.platform == "darwin":
    # gui_exe first: BUNDLE launches the first executable it sees, and COLLECT lists "spire" (the command
    # line) before "spire-gui". The plist keeps the app a normal foreground app with a Dock icon and menu bar.
    app = BUNDLE(  # noqa: F821
        gui_exe, coll, name="SPIRE.app", icon=str(ROOT / "packaging/SPIRE.icns"), bundle_identifier="org.spire-py.SPIRE",
        info_plist={"CFBundleName": "SPIRE", "CFBundleDisplayName": "SPIRE", "CFBundleExecutable": "spire-gui",
                    "LSBackgroundOnly": False, "NSHighResolutionCapable": True,
                    "NSRequiresAquaSystemAppearance": False})
