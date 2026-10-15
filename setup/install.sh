#!/bin/bash
# Recreate third_party/ + environments. Run from the repo root on a login node.
# Steps are sequential on purpose: parallel `conda create` runs corrupt the shared pkgs cache.
set -euo pipefail
ROOT=$(pwd)
ENVS=${ENVS:-/scratch/$USER/envs}
source ~/miniconda3/etc/profile.d/conda.sh
mkdir -p third_party logs

clone() {  # repo commit dir
  [[ -d third_party/$3 ]] || git clone https://github.com/$1.git third_party/$3
  git -C third_party/$3 checkout -q $2
}
clone zju3dv/GVHMR   ee960bb6e2ea2d381aa97f08e9b71ef320b624b1 GVHMR
clone YanjieZe/GMR   bb1bbe40774794fceb2a7c579a3464a28e68c844 GMR
clone mujocolab/mjlab 45b1e263ec1c3c0d2c3211b458135d80bb7030df mjlab

# mjlab (uv venv in third_party/mjlab/.venv; torch cu130). --managed-python is required:
# on miniconda's python, torch loads miniconda's old libstdc++ and OSMesa's LLVM can't load.
(cd third_party/mjlab && ~/.local/bin/uv sync --managed-python)

# GVHMR (torch 2.3 cu121 -> run on L40S/A100/H100, not Blackwell)
conda create -y -p $ENVS/gvhmr python=3.10
P=$ENVS/gvhmr/bin
$P/pip install "setuptools<70" wheel "numpy==1.23.5"
$P/pip install --no-build-isolation chumpy   # chumpy's setup.py imports pip
(cd third_party/GVHMR && $P/pip install -r requirements.txt && $P/pip install -e .)

# GVHMR checkpoints (official Google Drive is quota-limited; HF mirror has identical LFS files)
CK=third_party/GVHMR/inputs/checkpoints
for f in gvhmr/gvhmr_siga24_release.ckpt hmr2/epoch=10-step=25000.ckpt \
         vitpose/vitpose-h-multi-coco.pth yolo/yolov8x.pt dpvo/dpvo.pth; do
  [[ -f $CK/$f ]] || { mkdir -p $(dirname $CK/$f); curl -sL --fail -o $CK/$f "https://huggingface.co/camenduru/GVHMR/resolve/main/$f"; }
done

# GMR
conda create -y -p $ENVS/gmr python=3.10
(cd third_party/GMR && $ENVS/gmr/bin/pip install -e .)
conda install -y -p $ENVS/gmr -c conda-forge libstdcxx-ng

# Rendering on GPU nodes uses OSMesa from an env with mesalib (see slurm/env_mjlab.sh):
#   conda create -y -p $ENVS/osmesa -c conda-forge mesalib

# SMPL / SMPL-X body models (license: register at smpl.is.tue.mpg.de + smpl-x.is.tue.mpg.de),
# then: bash setup/link_body_models.sh <dir containing SMPLX_NEUTRAL.npz and SMPL_NEUTRAL.pkl>
echo "done"
