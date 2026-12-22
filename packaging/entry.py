"""Точка входа для PyInstaller: вне пакета, чтобы backend_fingerprint импортировался как обычный пакет."""
import multiprocessing

from backend_fingerprint.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
