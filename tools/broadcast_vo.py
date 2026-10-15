"""Camera rotation + zoom for broadcast footage -> GVHMR slam_results.pt.

GVHMR's SimpleVO fits an essential matrix between frames, which is degenerate for a camera
that only rotates (pycolmap returns no pose -> AttributeError). A broadcast camera pans,
tilts and zooms from a fixed position, so frame i maps to frame j by
    x_j ~ K(f_j) R_j R_i^T K(f_i)^-1 x_i          (principal point at image centre)
This script solves that model jointly over the clip (rotating-camera bundle adjustment,
as in panorama stitching):
  1. SIFT on every frame, players masked out with the YOLO boxes from select_track.py
  2. RANSAC-homography inlier matches for frame gaps {1, 2, 4, 8}
  3. least squares over per-frame rotation (frame 0 = identity) and log focal length,
     robust (Huber) reprojection residuals + weak smoothness prior on zoom.
     Longer gaps make the absolute focal observable through perspective distortion.
Output: T_w2c (L, 4, 4), same convention/format as SimpleVO (only R is used by GVHMR),
plus per-frame focal lengths (json) to pick GVHMR's --f_mm.

  python tools/broadcast_vo.py --video outputs/gvhmr/<name>/0_input_video.mp4 \
      --tracks outputs/track/kick_side/tracks.json --frame-offset 6 \
      --out outputs/gvhmr/<name>/preprocess/slam_results.pt --plot vo.png
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

DIAG_FULLFRAME_MM = (24**2 + 36**2) ** 0.5  # GVHMR maps f_mm via the image diagonal


def load_frames(path):
  cap = cv2.VideoCapture(path)
  frames = []
  while True:
    ok, f = cap.read()
    if not ok:
      return frames
    frames.append(f)


def features(frames, boxes, offset, scale):
  sift = cv2.SIFT_create(nfeatures=5000)
  feats = []
  for i, fr in enumerate(frames):
    g = cv2.cvtColor(cv2.resize(fr, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    m = np.full(g.shape, 255, np.uint8)
    if boxes is not None and 0 <= i + offset < len(boxes):
      for d in boxes[i + offset]:
        x0, y0, x1, y1 = (np.array(d["xyxy"]) * scale).astype(int)
        pw, ph = (x1 - x0) // 4, (y1 - y0) // 6
        m[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw] = 0
    m[: int(0.07 * g.shape[0]), int(0.85 * g.shape[1]):] = 0  # static UEFA logo overlay
    kp, des = sift.detectAndCompute(g, m)
    pts = np.float64([k.pt for k in kp]) / scale if kp else np.zeros((0, 2))
    feats.append((pts, des))
  return feats


def match(fa, fb, bf, max_pts=300):
  """RANSAC-homography inlier matches (full-res pixels), or None if missing/degenerate."""
  (pa, da), (pb, db) = fa, fb
  if da is None or db is None or len(pa) < 12 or len(pb) < 12:
    return None
  knn = bf.knnMatch(da, db, k=2)
  good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
  if len(good) < 15:
    return None
  p0 = pa[[m.queryIdx for m in good]]
  p1 = pb[[m.trainIdx for m in good]]
  H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
  if H is None or inl.sum() < 15:
    return None
  inl = inl.ravel().astype(bool)
  p0, p1 = p0[inl], p1[inl]
  # reject degenerate fits: inliers bunched in one small region, or implausible zoom
  spread = np.ptp(p0, axis=0)
  if spread[0] < 400 or spread[1] < 150:
    return None
  sc = np.sqrt(abs(np.linalg.det(H[:2, :2] / H[2, 2])))
  if not (0.8 < sc < 1.25):
    return None
  if len(p0) > max_pts:  # subsample for speed, keep spatial spread
    idx = np.random.default_rng(0).choice(len(p0), max_pts, replace=False)
    p0, p1 = p0[idx], p1[idx]
  return p0, p1


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--video", required=True)
  ap.add_argument("--tracks", help="tracks.json from tools/select_track.py (masks people)")
  ap.add_argument("--frame-offset", type=int, default=0, help="video frame 0 = tracks frame N")
  ap.add_argument("--gaps", default="1,2,4,8")
  ap.add_argument("--f-init", type=float, default=4000.0, help="initial focal of frame 0 (px)")
  ap.add_argument("--zoom-smooth", type=float, default=50.0, help="weight on d(log f)/dframe")
  ap.add_argument("--scale", type=float, default=0.5, help="feature detection scale")
  ap.add_argument("--out", required=True)
  ap.add_argument("--plot")
  a = ap.parse_args()

  frames = load_frames(a.video)
  N = len(frames)
  Hh, Ww = frames[0].shape[:2]
  c = np.array([Ww / 2, Hh / 2])
  boxes = json.loads(Path(a.tracks).read_text())["frames"] if a.tracks else None
  feats = features(frames, boxes, a.frame_offset, a.scale)
  bf = cv2.BFMatcher(cv2.NORM_L2)

  pairs = []  # (i, j, p_i centred, p_j centred)
  gaps = [int(g) for g in a.gaps.split(",")]
  for g in gaps:
    for i in range(N - g):
      m = match(feats[i], feats[i + g], bf)
      if m is not None:
        pairs.append((i, i + g, m[0] - c, m[1] - c))
  n_gap1 = {i for i, j, *_ in pairs if j == i + 1}
  missing = [i for i in range(N - 1) if i not in n_gap1]
  print(f"[broadcast_vo] {N} frames, {len(pairs)} matched pairs, consecutive pairs missing: {missing}")

  # --- init: chain gap-1 homographies; zoom from the homography scale, R = K_j^-1 H K_i
  R, f = [np.eye(3)], [a.f_init]
  by_pair = {(i, j): (p, q) for i, j, p, q in pairs}
  for i in range(N - 1):
    if (i, i + 1) in by_pair:
      p, q = by_pair[(i, i + 1)]
      Hm, _ = cv2.findHomography(p, q, 0)
      sc = np.sqrt(abs(np.linalg.det(Hm[:2, :2] / Hm[2, 2])))
      fj = f[-1] * sc
      M = np.diag([1 / fj, 1 / fj, 1.0]) @ Hm @ np.diag([f[-1], f[-1], 1.0])
      U, _, Vt = np.linalg.svd(M)
      Rd = U @ Vt
      if np.linalg.det(Rd) < 0:
        Rd = U @ np.diag([1, 1, -1]) @ Vt
    else:  # constant angular velocity / zoom
      Rd = R[-1] @ R[-2].T if len(R) > 1 else np.eye(3)
      fj = f[-1] * (f[-1] / f[-2] if len(f) > 1 else 1.0)
    R.append(Rd @ R[-1])
    f.append(fj)
  x0 = np.concatenate([Rotation.from_matrix(np.stack(R[1:])).as_rotvec().ravel(), np.log(f)])

  def unpack(x):
    rv = np.vstack([np.zeros(3), x[: 3 * (N - 1)].reshape(N - 1, 3)])
    return Rotation.from_rotvec(rv).as_matrix(), np.exp(x[3 * (N - 1):])

  n_res = sum(2 * len(p) for _, _, p, _ in pairs) + (N - 1)

  def residuals(x):
    Rs, fs = unpack(x)
    out = []
    for i, j, p, q in pairs:
      rays = np.column_stack([p / fs[i], np.ones(len(p))])  # cam i
      rj = rays @ (Rs[j] @ Rs[i].T).T  # cam j
      proj = fs[j] * rj[:, :2] / rj[:, 2:3]
      out.append((proj - q).ravel())
    lf = x[3 * (N - 1):]
    out.append(a.zoom_smooth * np.diff(lf))
    return np.concatenate(out)

  S = lil_matrix((n_res, len(x0)), dtype=int)
  r = 0
  for i, j, p, _ in pairs:
    rows = slice(r, r + 2 * len(p))
    for k in (i, j):
      if k > 0:
        S[rows, 3 * (k - 1):3 * k] = 1
      S[rows, 3 * (N - 1) + k] = 1
    r += 2 * len(p)
  for k in range(N - 1):
    S[r + k, 3 * (N - 1) + k] = 1
    S[r + k, 3 * (N - 1) + k + 1] = 1

  sol = least_squares(residuals, x0, jac_sparsity=S, loss="huber", f_scale=2.0, x_scale="jac",
                      max_nfev=200, verbose=1)
  Rs, fs = unpack(sol.x)
  res = residuals(sol.x)[: n_res - (N - 1)].reshape(-1, 2)
  err = np.linalg.norm(res, axis=1)
  print(f"[broadcast_vo] reprojection error median {np.median(err):.2f}px, p90 {np.percentile(err, 90):.2f}px")

  T = np.tile(np.eye(4), (N, 1, 1))
  T[:, :3, :3] = Rs  # R_w2c with world = camera at frame 0
  T = T.astype(np.float32)
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  torch.save(T, a.out)
  # camera pan/tilt in a y-down camera frame: yaw about -y (pan right +), pitch about x
  eul = np.array([Rotation.from_matrix(Rm.T).as_euler("YXZ", degrees=True) for Rm in Rs])
  meta = {
    "focal_px": fs.round(1).tolist(),
    "focal_mm_fullframe_equiv": (fs * DIAG_FULLFRAME_MM / (Ww**2 + Hh**2) ** 0.5).round(1).tolist(),
    "pan_deg": eul[:, 0].round(2).tolist(), "tilt_deg": eul[:, 1].round(2).tolist(), "roll_deg": eul[:, 2].round(2).tolist(),
    "reproj_err_px_median": float(np.median(err)), "pairs": len(pairs), "missing_consecutive": missing,
  }
  Path(a.out).with_suffix(".json").write_text(json.dumps(meta))
  fmm = np.array(meta["focal_mm_fullframe_equiv"])
  print(f"[broadcast_vo] focal {fs[0]:.0f}->{fs[-1]:.0f}px ({fmm[0]:.0f}->{fmm[-1]:.0f}mm, median {np.median(fmm):.0f}mm); "
        f"pan range {eul[:,0].min():.1f}..{eul[:,0].max():.1f} deg, tilt {eul[:,1].min():.1f}..{eul[:,1].max():.1f}, "
        f"roll {eul[:,2].min():.1f}..{eul[:,2].max():.1f} -> {a.out}")

  if a.plot:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURF, INK, INK2, GRID, C1 = "#1a1a19", "#ffffff", "#c3c2b7", "#383835", "#3987e5"
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.8))
    fig.patch.set_facecolor(SURF)
    panels = ((eul[:, 0], "camera pan vs frame 0 (deg)"), (eul[:, 1], "camera tilt vs frame 0 (deg)"),
              (fmm, "focal length (mm, full-frame equiv.)"))
    for ax, (y, title) in zip(axs, panels):
      ax.set_facecolor(SURF)
      ax.plot(np.arange(N), y, color=C1, lw=2)
      ax.set_title(title, color=INK, fontsize=10, loc="left")
      ax.grid(True, color=GRID, lw=0.6)
      ax.tick_params(colors=INK2, labelsize=8)
      for s in ax.spines.values():
        s.set_visible(False)
      ax.set_xlabel("frame", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.plot, dpi=120, facecolor=SURF)


if __name__ == "__main__":
  main()
