# PyInstaller spec: builds a folder with a fimufit executable that needs no Python install.
#   pip install ".[build]"
#   pyinstaller packaging/fimufit.spec --noconfirm
# Result: dist/fimufit/fimufit(.exe). Zip that folder to share it.
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = os.path.abspath(os.path.join(SPECPATH, ".."))
datas = [
    (os.path.join(root, "mufit", "ui", "static"), os.path.join("mufit", "ui", "static")),
    (os.path.join(root, "mufit", "sample_data"), os.path.join("mufit", "sample_data")),
]
datas += [d for d in collect_data_files("plotly") if d[0].endswith("plotly.min.js")]
hidden = collect_submodules("uvicorn") + ["multipart", "python_multipart"]

a = Analysis(
    [os.path.join(SPECPATH, "fimufit_app.py")],
    pathex=[root],
    datas=datas,
    hiddenimports=hidden,
    excludes=["matplotlib", "seaborn", "tkinter", "IPython", "notebook", "PyQt5", "PySide6", "skimage",
              "pkg_resources", "setuptools", "pytest", "sklearn"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="fimufit", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="fimufit")
