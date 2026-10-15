"""Run mjlab's csv_to_npz conversion but save locally instead of uploading to WandB.

mjlab.scripts.csv_to_npz hardcodes `/tmp/motion.npz` (shared between users on a
cluster node) and always uploads to a WandB registry. This wrapper reuses its
conversion logic unchanged -- mjlab's docs require its own converter because the
NPZ body ordering is engine-specific -- and redirects the outputs.

Run with mjlab's venv:
  third_party/mjlab/.venv/bin/python tools/csv_to_npz_local.py \
      --input-file data/lafan1_g1/dance1_subject2.csv --output-file data/motions/dance1_subject2.npz \
      --input-fps 30 --render
"""

import os
import sys
import types
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy
import numpy as np
import tyro


def main(
  input_file: str,
  output_file: str,
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
  render: bool = False,
  line_range: tuple[int, int] | None = None,
):
  """Convert a Unitree-convention G1 CSV (xyz, quat xyzw, 29 joints) to an mjlab motion NPZ.

  Args:
    input_file: Input CSV.
    output_file: Output .npz path. With --render, a preview .mp4 is written next to it.
    input_fps: Frame rate of the CSV.
    output_fps: Frame rate of the NPZ (mjlab tracking uses 50).
    device: Torch/Warp device.
    render: Also render a preview video of the replayed motion.
    line_range: 1-indexed inclusive CSV line range to convert.
  """
  out = Path(output_file).resolve()
  out.parent.mkdir(parents=True, exist_ok=True)
  video = out.with_suffix(".mp4")

  # Stub wandb so the converter's upload step is a no-op.
  fake_run = types.SimpleNamespace(
    log_artifact=lambda **kw: None,
    link_artifact=lambda **kw: None,
  )
  sys.modules["wandb"] = types.SimpleNamespace(
    init=lambda **kw: fake_run,
    log=lambda *a, **kw: None,
    finish=lambda: None,
    Video=lambda *a, **kw: None,
  )

  # Redirect the hardcoded output paths.
  real_savez, real_write_video = np.savez, mediapy.write_video

  def savez(path, *args, **kwargs):
    if str(path) == "/tmp/motion.npz":
      path = out
    return real_savez(path, *args, **kwargs)

  def write_video(path, *args, **kwargs):
    if str(path) == "./motion.mp4":
      path = video
    return real_write_video(path, *args, **kwargs)

  np.savez = savez
  mediapy.write_video = write_video

  from mjlab.scripts import csv_to_npz

  csv_to_npz.main(
    input_file=input_file,
    output_name=out.stem,
    input_fps=input_fps,
    output_fps=output_fps,
    device=device,
    render=render,
    line_range=line_range,
  )
  print(f"[csv_to_npz_local] saved {out}" + (f" and {video}" if render else ""))


if __name__ == "__main__":
  tyro.cli(main)
