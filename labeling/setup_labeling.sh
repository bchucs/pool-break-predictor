#!/usr/bin/env bash
# Set up a machine (Linux or macOS) to run label_breaks.py, without uv.
# Needs Python 3.12 or 3.13. On Linux, pooltool needs a panda3d 1.11 dev
# build, which comes from the Panda3D archive index (per pooltool's docs).
# The physics doesn't use panda3d, but `import pooltool` loads it.
#
#   bash labeling/setup_labeling.sh            # creates .venv-label
#   .venv-label/bin/python labeling/label_breaks.py --part 1/3 ...
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root
PY=${PYTHON:-python3.12}
$PY -m venv .venv-label
.venv-label/bin/pip install --upgrade pip
.venv-label/bin/pip install "pooltool-billiards==1.0.1" "numpy>=2.5" "pandas>=3.1" "pyarrow>=26" \
  --extra-index-url https://archive.panda3d.org/
.venv-label/bin/pip install --no-deps -e .   # makes `import core` work
.venv-label/bin/python -c "import pooltool; from core import bot, fastplan; print('ok, pooltool', pooltool.__version__)"
