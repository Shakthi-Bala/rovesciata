"""Recover a UEFA broadcast camera (position, orientation, zoom) from pitch landmarks in one frame.

Broadcast cameras stand still and pan/tilt/zoom, so one calibrated frame per angle fixes where the
camera is; blender_render then places its camera there with that zoom and follows the action.
Landmarks are FIFA pitch points in the render's pitch frame: goal line x = 0 at the goal Ronaldo
scored in, the field toward -x, y to the attacker's LEFT (facing the goal), z up. Named points:

  post_l / post_r (y = +3.66 / -3.66), bar_l / bar_r (z = 2.44), six_l / six_r (goal-area corners
  on the goal line, y = +-9.16), six_fl / six_fr (front corners, x = -5.5), box_l / box_r (penalty
  area on the goal line, y = +-20.16), box_fl / box_fr (front corners, x = -16.5), spot (-11, 0),
  arc_l / arc_r (penalty arc meets the box front, y = +-7.31), arc_top (-20.15, 0), corner_l / corner_r (y = +-34),
  half_l / half_r (halfway line at the touchlines, x = -52.5), centre (-52.5, 0)

  python tools/calibrate_shot.py shots/main_live.json      # {"image": [w, h], "frame_s": 11.0,
                                                           #  "points": {"post_l": [u, v], ...}}

Solves PnP (principal point at the image centre, no distortion) for focal lengths over a log grid,
keeps the lowest reprojection error, writes <json>.cam.json: position, forward, up, focal_px,
lens_mm (36 mm sensor width), reprojection_px. Run with any python that has OpenCV.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

W_GOAL, H_BAR = 3.66, 2.44
P = {
  "post_l": (0, W_GOAL, 0), "post_r": (0, -W_GOAL, 0), "bar_l": (0, W_GOAL, H_BAR), "bar_r": (0, -W_GOAL, H_BAR),
  "six_l": (0, 9.16, 0), "six_r": (0, -9.16, 0), "six_fl": (-5.5, 9.16, 0), "six_fr": (-5.5, -9.16, 0),
  "box_l": (0, 20.16, 0), "box_r": (0, -20.16, 0), "box_fl": (-16.5, 20.16, 0), "box_fr": (-16.5, -20.16, 0),
  "spot": (-11, 0, 0), "arc_l": (-16.5, 7.31, 0), "arc_r": (-16.5, -7.31, 0), "arc_top": (-20.15, 0, 0),
  "corner_l": (0, 34, 0), "corner_r": (0, -34, 0), "half_l": (-52.5, 34, 0), "half_r": (-52.5, -34, 0),
  "centre": (-52.5, 0, 0),
}


def solve(spec):
  import cv2

  w, h = spec["image"]
  names = [n for n in spec["points"] if n in P]
  X = np.array([P[n] for n in names], np.float64)
  U = np.array([spec["points"][n] for n in names], np.float64)
  best = None
  for f in np.exp(np.linspace(math.log(400), math.log(30000), 400)):
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    ok, rv, tv = cv2.solvePnP(X, U, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if ok:
      ok, rv, tv = cv2.solvePnP(X, U, K, None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
      continue
    proj, _ = cv2.projectPoints(X, rv, tv, K, None)
    err = float(np.sqrt(np.mean(np.sum((proj[:, 0] - U) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rv)
    C = (-R.T @ tv).ravel()
    if C[2] <= 0:  # under the pitch: the mirror solution
      continue
    if best is None or err < best[0]:
      best = (err, f, R, C, rv, tv)
  err, f, R, C, rv, tv = best
  fwd = R.T @ np.array([0.0, 0.0, 1.0])
  up = -(R.T @ np.array([0.0, 1.0, 0.0]))
  return {"position": C.tolist(), "forward": fwd.tolist(), "up": up.tolist(), "focal_px": float(f),
          "lens_mm": float(f * 36.0 / w), "reprojection_px": err, "points_used": names, "image": [w, h],
          "frame_s": spec.get("frame_s")}


def main():
  for path in sys.argv[1:]:
    spec = json.loads(Path(path).read_text())
    cam = solve(spec)
    out = Path(path).with_suffix(".cam.json")
    out.write_text(json.dumps(cam, indent=1))
    c, fw = np.array(cam["position"]), np.array(cam["forward"])
    print(f"[calib] {Path(path).stem}: camera at x {c[0]:.1f} y {c[1]:.1f} z {c[2]:.1f} m, looking "
          f"{np.degrees(math.atan2(fw[1], fw[0])):.0f} deg / tilt {np.degrees(math.asin(fw[2])):.0f} deg, "
          f"lens {cam['lens_mm']:.0f} mm, reprojection {cam['reprojection_px']:.1f} px ({len(cam['points_used'])} points) -> {out}")


if __name__ == "__main__":
  main()
