"""Re-pin a motion's post-touchdown frames to the floor using mjlab's G1 collision model.

stitch_landing.py grounds the landing with GMR's G1 model, whose collision geometry differs from
the mjlab G1 that the policy is trained on: in mjlab's model the lying/rolling reference floated
4-14 cm above the floor. This shifts each frame from `--from-frame` on vertically so that the
lowest mjlab collision point touches the floor (5-frame moving average); earlier frames (run-up,
flight) are left unchanged.

  third_party/mjlab/.venv/bin/python tools/reground_mjlab.py --csv <in.csv> --out <out.csv> --from-frame 100
"""

import argparse

import mujoco
import numpy as np

from mjlab.asset_zoo.robots import get_g1_robot_cfg


def lowest(m, d):
  low = np.inf
  for g in range(m.ngeom):
    if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
      continue
    t, r, z = m.geom_type[g], m.geom_size[g, 0], d.geom_xpos[g, 2]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
      low = min(low, z - r)
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
      low = min(low, z - abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) * m.geom_size[g, 1] - r)
    else:
      low = min(low, z - m.geom_rbound[g])
  return low


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--csv", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--from-frame", type=int, required=True)
  a = ap.parse_args()

  m = get_g1_robot_cfg().spec_fn().compile()
  d = mujoco.MjData(m)
  c = np.loadtxt(a.csv, delimiter=",")
  lows = np.zeros(len(c))
  for i, row in enumerate(c):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = row[:3], row[[6, 3, 4, 5]], row[7:]
    mujoco.mj_forward(m, d)
    lows[i] = lowest(m, d)
  f = a.from_frame
  seg = lows[f:]
  k = 5
  seg = np.convolve(np.pad(seg, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
  # blend the correction in over 5 frames so the touchdown frame doesn't jump
  ramp = np.clip(np.arange(len(seg)) / 5.0, 0.0, 1.0)
  c[f:, 2] -= seg * ramp
  np.savetxt(a.out, c, delimiter=",", fmt="%.6f")
  print(f"[reground] lowest point before: frames<{f} min {lows[:f].min():.3f}; frames>={f} mean {lows[f:].mean():.3f} "
        f"max {lows[f:].max():.3f} -> corrected by {seg.mean():.3f} m on average; wrote {a.out}")


if __name__ == "__main__":
  main()
