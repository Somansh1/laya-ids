#!/bin/bash
# Create the laya-ids conda environment and install Laya from source.
# Run on a machine with internet access (on the cluster: the login node).
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda create -y -q -n laya-ids python=3.11
conda activate laya-ids
pip install -q torch --index-url https://download.pytorch.org/whl/cu126
pip install -q -r requirements.txt
[ -d laya-repo ] || git clone --depth 1 https://github.com/NandhaKishorM/laya.git laya-repo
pip install -q -e ./laya-repo
# compute nodes have no internet: cache the Laya weights now
hf download convaiinnovations/laya
python -c "import torch, transformers, xgboost, laya; print('OK', torch.__version__, transformers.__version__, xgboost.__version__)"
