# -*- mode: python ; coding: utf-8 -*-
# Сборка одного исполняемого файла backend-fingerprint (onefile).
# Запуск: scripts/build.sh  (или ./venv/bin/pyinstaller --clean --noconfirm packaging/backend-fingerprint.spec)
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent

# uvicorn подгружает протоколы, циклы и lifespan по строковым именам — статический анализ их не видит.
hidden = collect_submodules("uvicorn") + [
    "backend_fingerprint.service",
    "backend_fingerprint.catalog",
]

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "backend_fingerprint" / "suites" / "*.yaml"), "backend_fingerprint/suites")],
    hiddenimports=hidden,
    # transformers/torch не включаем: бинарник был бы на гигабайты больше.
    # Проверка токенов в прокси-режиме в такой сборке отключается (см. README).
    excludes=["tkinter", "pytest", "_pytest", "transformers", "torch", "tensorflow", "IPython",
              "matplotlib", "PIL", "scipy", "pandas", "PyInstaller"],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="backend-fingerprint",
    console=True,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
)
