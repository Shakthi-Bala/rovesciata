"""Cut a kick+landing motion while lying on the ground and bring it to rest.

Frames up to --cut, then the last per-frame motion (root position, root rotation, joints) is
continued with exponentially decaying velocity for --settle-s (so the body slides/settles to a
stop instead of freezing in one frame), then the final pose is held still for --hold-s.
Re-ground afterwards with tools/reground_mjlab.py.

  python tools/make_land_and_lie.py --csv data/retarget/kick_with_landing_75fps.csv --cut 116 \
      --out data/retarget/kick_land_lie_75fps.csv
"""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation as R


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--csv", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--cut", type=int, required=True)
  ap.add_argument("--fps", type=float, default=75.0)
  ap.add_argument("--settle-s", type=float, default=0.3)
  ap.add_argument("--hold-s", type=float, default=0.8)
  a = ap.parse_args()

  c = np.loadtxt(a.csv, delimiter=",")[: a.cut + 1]  # xyz, quat xyzw, joints
  dp = c[-1, :3] - c[-2, :3]
  dj = c[-1, 7:] - c[-2, 7:]
  dr = (R.from_quat(c[-1, 3:7]) * R.from_quat(c[-2, 3:7]).inv()).as_rotvec()
  n_settle, n_hold = int(round(a.settle_s * a.fps)), int(round(a.hold_s * a.fps))
  tau = n_settle / 4.0  # ~2% of the velocity left at the end of the settle phase
  rows, last = [], c[-1].copy()
  for k in range(1, n_settle + 1):
    w = np.exp(-k / tau)
    nxt = last.copy()
    nxt[:2] += w * dp[:2]  # horizontal slide; height is re-grounded afterwards
    nxt[3:7] = (R.from_rotvec(w * dr) * R.from_quat(last[3:7])).as_quat()
    nxt[7:] += w * dj
    rows.append(nxt)
    last = nxt
  rows += [last.copy() for _ in range(n_hold)]
  out = np.concatenate([c, np.array(rows)])
  np.savetxt(a.out, out, delimiter=",", fmt="%.6f")
  print(f"[land_and_lie] {a.cut + 1} frames + {n_settle} settle + {n_hold} hold = {len(out)} "
        f"({len(out) / a.fps:.2f} s); wrote {a.out}")


if __name__ == "__main__":
  main()
