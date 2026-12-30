#!/bin/bash
set -ev

cd "$(dirname "$0")/.."
. source/install/build_parallel.sh

uv venv --python 3.12 --allow-existing .venv
export VIRTUAL_ENV="${PWD}/.venv"
export PATH="${VIRTUAL_ENV}/bin:${PATH}"
uv pip install --group dev --group pin_pytorch_cpu --torch-backend cpu
PYTORCH_ROOT=$(python -c 'import torch; print(torch.__path__[0])')
export PYTORCH_ROOT
uv pip install --torch-backend cpu -e '.[torch,lmp,test,docs]'
prek install
