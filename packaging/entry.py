"""Точка входа для PyInstaller: вне пакета, чтобы llmverify импортировался как обычный пакет."""
import multiprocessing

from llmverify.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
