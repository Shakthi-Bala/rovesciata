#!/bin/bash
# Link licensed SMPL/SMPL-X body models into the places GVHMR and GMR look for them.
#   bash setup/link_body_models.sh /path/to/models_dir
# models_dir is searched recursively (zips are unpacked first) for:
#   SMPLX_NEUTRAL.npz  required  (models_smplx_v1_1.zip from https://smpl-x.is.tue.mpg.de)
#   SMPL_NEUTRAL.pkl   optional  (SMPL v1.1: basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl, from
#                      https://smpl.is.tue.mpg.de). Only GVHMR's overlay videos use it;
#                      tools/gvhmr_demo.py renders with the SMPL-X mesh when it is absent.
set -euo pipefail
SRC=$(realpath "${1:?usage: $0 <models_dir>}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
for z in "$SRC"/*.zip; do
  [[ -f $z ]] && unzip -n -q "$z" -d "$SRC/$(basename "$z" .zip)"
done

find1() { find "$SRC" -iname "$1" | head -1; }
SMPLX=$(find1 SMPLX_NEUTRAL.npz)
SMPL=$(find1 SMPL_NEUTRAL.pkl); [[ -n $SMPL ]] || SMPL=$(find1 'basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl')
[[ -n $SMPLX ]] || { echo "SMPLX_NEUTRAL.npz not found under $SRC"; exit 1; }

mkdir -p "$ROOT/data/body_models/smplx"
[[ $SMPLX -ef $ROOT/data/body_models/smplx/SMPLX_NEUTRAL.npz ]] || cp -n "$SMPLX" "$ROOT/data/body_models/smplx/SMPLX_NEUTRAL.npz"
GV=$ROOT/third_party/GVHMR/inputs/checkpoints/body_models
mkdir -p "$GV/smplx"
ln -sf "$ROOT/data/body_models/smplx/SMPLX_NEUTRAL.npz" "$GV/smplx/SMPLX_NEUTRAL.npz"
if [[ -n $SMPL ]]; then
  mkdir -p "$ROOT/data/body_models/smpl" "$GV/smpl"
  cp -n "$SMPL" "$ROOT/data/body_models/smpl/SMPL_NEUTRAL.pkl"
  ln -sf "$ROOT/data/body_models/smpl/SMPL_NEUTRAL.pkl" "$GV/smpl/SMPL_NEUTRAL.pkl"
else
  echo "note: SMPL_NEUTRAL.pkl not found (optional) -> GVHMR videos use the SMPL-X mesh"
fi

GM=$ROOT/third_party/GMR/assets/body_models/smplx
mkdir -p "$GM"
ln -sf "$ROOT/data/body_models/smplx/SMPLX_NEUTRAL.npz" "$GM/SMPLX_NEUTRAL.npz"
echo "linked: $SMPLX -> GVHMR + GMR${SMPL:+;  $SMPL -> GVHMR}"
