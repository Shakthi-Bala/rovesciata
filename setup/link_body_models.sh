#!/bin/bash
# Link licensed SMPL/SMPL-X body models into the places GVHMR and GMR look for them.
#   bash setup/link_body_models.sh /path/to/models_dir
# models_dir must contain (searched recursively): SMPLX_NEUTRAL.npz and SMPL_NEUTRAL.pkl
# (download after registering at https://smpl-x.is.tue.mpg.de and https://smpl.is.tue.mpg.de;
#  SMPL_NEUTRAL.pkl ships as basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl in SMPL v1.1).
set -euo pipefail
SRC=$(realpath "${1:?usage: $0 <models_dir>}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)

find1() { find "$SRC" -iname "$1" | head -1; }
SMPLX=$(find1 SMPLX_NEUTRAL.npz)
SMPL=$(find1 SMPL_NEUTRAL.pkl); [[ -n $SMPL ]] || SMPL=$(find1 'basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl')
[[ -n $SMPLX ]] || { echo "SMPLX_NEUTRAL.npz not found under $SRC"; exit 1; }
[[ -n $SMPL ]] || { echo "SMPL_NEUTRAL.pkl not found under $SRC"; exit 1; }

mkdir -p "$ROOT/data/body_models/smplx" "$ROOT/data/body_models/smpl"
cp -n "$SMPLX" "$ROOT/data/body_models/smplx/SMPLX_NEUTRAL.npz"
cp -n "$SMPL" "$ROOT/data/body_models/smpl/SMPL_NEUTRAL.pkl"

GV=$ROOT/third_party/GVHMR/inputs/checkpoints/body_models
mkdir -p "$GV/smplx" "$GV/smpl"
ln -sf "$ROOT/data/body_models/smplx/SMPLX_NEUTRAL.npz" "$GV/smplx/SMPLX_NEUTRAL.npz"
ln -sf "$ROOT/data/body_models/smpl/SMPL_NEUTRAL.pkl" "$GV/smpl/SMPL_NEUTRAL.pkl"

GM=$ROOT/third_party/GMR/assets/body_models/smplx
mkdir -p "$GM"
ln -sf "$ROOT/data/body_models/smplx/SMPLX_NEUTRAL.npz" "$GM/SMPLX_NEUTRAL.npz"
echo "linked: $SMPLX -> GVHMR + GMR;  $SMPL -> GVHMR"
