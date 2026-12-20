#!/usr/bin/env bash
# Сборка исполняемого файла llmverify через PyInstaller.
# Запускать из корня проекта. Бинарник: dist/llmverify (Linux/macOS) или dist/llmverify.exe (Windows).
# Бинарник привязан к ОС/архитектуре и (на Linux) к версии glibc машины сборки —
# для переносимости собирайте на самой старой целевой системе или через packaging/Dockerfile.build.
set -euo pipefail

[[ -x ./venv/bin/python ]] || { echo "нет ./venv — создайте: python3 -m venv venv" >&2; exit 1; }

./venv/bin/pip install -q -r requirements-runtime.txt -r requirements-build.txt
./venv/bin/pyinstaller --clean --noconfirm \
  --workpath tmp/pyinstaller-build \
  --distpath dist \
  packaging/llmverify.spec

BIN=dist/llmverify
[[ -f dist/llmverify.exe ]] && BIN=dist/llmverify.exe
"$BIN" --version
"$BIN" suites >/dev/null
( cd dist && sha256sum "$(basename "$BIN")" > "$(basename "$BIN").sha256" )
echo "готово: $BIN ($(du -h "$BIN" | cut -f1)), sha256 в $BIN.sha256"
