"""Run GVHMR's demo (tools/demo/demo.py) with an SMPL-X-only fallback for its videos.

The demo's motion estimate (hmr4d_results.pt) needs only SMPL-X. Its two overlay videos
convert SMPL-X vertices to SMPL topology (smplx2smpl_sparse.pt, shipped) and take the mesh
faces from the licensed SMPL model. If SMPL_NEUTRAL.pkl is absent, render the SMPL-X mesh
directly instead: identity vertex map, SMPL-X faces, and the first 22 rows of the SMPL-X joint
regressor (the SMPL-X body joints 0-21 are the SMPL joints 0-21; the demo uses only pelvis,
hips and shoulders for ground/heading).

Run from third_party/GVHMR (its config paths are relative), same args as demo.py:
  python ../../tools/gvhmr_demo.py --video <clip.mp4> --output_root <dir> [-s] [--verbose]
"""

import contextlib
import sys
from pathlib import Path

import torch

sys.argv[0] = "tools/demo/demo.py"
sys.path.insert(0, "tools/demo")
import demo  # noqa: E402

SMPL_PKL = Path("inputs/checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl")


@contextlib.contextmanager
def smplx_render_fallback():
  """Only around the render calls: the model itself needs the real smplx2smpl map
  (EnDecoder regresses COCO joints from SMPL vertices), so torch.load must stay intact
  while the model is built/run."""
  if SMPL_PKL.exists():
    yield
    return
  print(f"[gvhmr_demo] {SMPL_PKL} missing -> rendering with the SMPL-X mesh")
  _make_smplx, _load = demo.make_smplx, torch.load
  _smplx = _make_smplx("supermotion")

  def make_smplx(type="neu_fullpose", **kw):
    return _smplx if type == "smpl" else _make_smplx(type, **kw)

  def load(path, *a, **kw):
    p = str(path)
    if p.endswith("smplx2smpl_sparse.pt"):
      n = int(_smplx.faces.max()) + 1
      idx = torch.arange(n)
      return torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(n), (n, n))
    if p.endswith("smpl_neutral_J_regressor.pt"):
      jr = getattr(_smplx, "J_regressor", None)
      if jr is None:
        jr = _smplx.bm.J_regressor
      return jr[:22].float()
    return _load(path, *a, **kw)

  demo.make_smplx, torch.load = make_smplx, load
  try:
    yield
  finally:
    demo.make_smplx, torch.load = _make_smplx, _load


cfg = demo.parse_args_to_cfg()
paths = cfg.paths
demo.run_preprocess(cfg)
data = demo.load_data_dict(cfg)
if not Path(paths.hmr4d_results).exists():
  model = demo.hydra.utils.instantiate(cfg.model, _recursive_=False)
  model.load_pretrained_model(cfg.ckpt_path)
  model = model.eval().cuda()
  pred = demo.detach_to_cpu(model.predict(data, static_cam=cfg.static_cam))
  torch.save(pred, paths.hmr4d_results)
  print(f"[gvhmr_demo] saved {paths.hmr4d_results}")
with smplx_render_fallback():
  demo.render_incam(cfg)
  demo.render_global(cfg)
if not Path(paths.incam_global_horiz_video).exists():
  demo.merge_videos_horizontal([paths.incam_video, paths.global_video], paths.incam_global_horiz_video)
