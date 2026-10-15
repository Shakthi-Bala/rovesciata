"""Camera rotation for broadcast footage (pan/tilt/zoom from a fixed position) -> GVHMR slam_results.pt.

GVHMR's SimpleVO fits an essential matrix between frames, which is degenerate for a camera
that only rotates (pycolmap returns no pose -> AttributeError). For a rotating camera the
frame-to-frame map is a homography H = K R K^-1, so per frame pair:
  SIFT matches (players masked out using the YOLO boxes) -> RANSAC homography
  -> R = polar(K^-1 H K)  (nearest rotation; absorbs small zoom changes)
and T_w2c[i] = [R_delta | 0] @ T_w2c[i-1], same convention/format as SimpleVO
((L, 4, 4) numpy in preprocess/slam_results.pt, only R is used by GVHMR).

K must match what GVHMR uses for the same run (default estimate_K, or --f-mm).

  python tools/broadcast_vo.py --video outputs/gvhmr/<name>/0_input_video.mp4 \
      --tracks outputs/track/kick_side/tracks.json --frame-offset 6 \
      --out outputs/gvhmr/<name>/preprocess/slam_results.pt [--f-mm 120] --plot vo.png
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent


def gvhmr_K(w, h, f_mm):
  sys.path.insert(0, str(REPO / "third_party" / "GVHMR"))
  from hmr4d.utils.geo.hmr_cam import create_camera_sensor, estimate_K

  K = estimate_K(w, h) if f_mm is None else create_camera_sensor(w, h, f_mm)[2]
  return K.reshape(-1, 3, 3)[0].numpy().astype(np.float64)


def nearest_rotation(M):
  U, _, Vt = np.linalg.svd(M)
  R = U @ Vt
  if np.linalg.det(R) < 0:
    R = U @ np.diag([1, 1, -1]) @ Vt
  return R


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--video", required=True)
  ap.add_argument("--tracks", help="tracks.json from tools/select_track.py (masks people)")
  ap.add_argument("--frame-offset", type=int, default=0, help="video frame 0 = tracks frame N")
  ap.add_argument("--f-mm", type=float)
  ap.add_argument("--scale", type=float, default=0.5)
  ap.add_argument("--out", required=True)
  ap.add_argument("--plot")
  a = ap.parse_args()

  cap = cv2.VideoCapture(a.video)
  frames = []
  while True:
    ok, f = cap.read()
    if not ok:
      break
    frames.append(f)
  H0, W0 = frames[0].shape[:2]
  K = gvhmr_K(W0, H0, a.f_mm)
  S = np.diag([a.scale, a.scale, 1.0])  # full-res <- downscaled pixel coords
  Ks = S @ K
  Ks_inv = np.linalg.inv(Ks)

  boxes = None
  if a.tracks:
    boxes = json.loads(Path(a.tracks).read_text())["frames"]

  def gray_and_mask(i):
    g = cv2.cvtColor(cv2.resize(frames[i], None, fx=a.scale, fy=a.scale), cv2.COLOR_BGR2GRAY)
    m = np.full(g.shape, 255, np.uint8)
    if boxes is not None and 0 <= i + a.frame_offset < len(boxes):
      for d in boxes[i + a.frame_offset]:
        x0, y0, x1, y1 = (np.array(d["xyxy"]) * a.scale).astype(int)
        pw, ph = (x1 - x0) // 4, (y1 - y0) // 6
        m[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw] = 0
    m[: int(0.06 * g.shape[0]), int(0.85 * g.shape[1]):] = 0  # UEFA logo (static overlay)
    return g, m

  sift = cv2.SIFT_create(nfeatures=4000)
  matcher = cv2.BFMatcher(cv2.NORM_L2)
  T = [np.eye(4)]
  stats = []
  prev = sift.detectAndCompute(*gray_and_mask(0))
  for i in range(1, len(frames)):
    cur = sift.detectAndCompute(*gray_and_mask(i))
    R = None
    n_in = 0
    if prev[1] is not None and cur[1] is not None and len(prev[0]) > 8 and len(cur[0]) > 8:
      knn = matcher.knnMatch(prev[1], cur[1], k=2)
      good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
      if len(good) >= 12:
        p0 = np.float32([prev[0][m.queryIdx].pt for m in good])
        p1 = np.float32([cur[0][m.trainIdx].pt for m in good])
        Hm, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
        if Hm is not None:
          n_in = int(inl.sum())
          R = nearest_rotation(Ks_inv @ Hm @ Ks)
    if R is None:  # fall back to constant angular velocity
      R = T[-1][:3, :3] @ T[-2][:3, :3].T if len(T) > 1 else np.eye(3)
      print(f"[broadcast_vo] frame {i}: no homography, constant-velocity fallback")
    Td = np.eye(4)
    Td[:3, :3] = R
    T.append(Td @ T[-1])
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    stats.append((i, n_in, ang))
    prev = cur

  T = np.stack(T).astype(np.float32)
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  torch.save(T, a.out)
  inl = np.array([s[1] for s in stats])
  angs = np.array([s[2] for s in stats])
  total = np.degrees(np.arccos(np.clip((np.trace(T[-1, :3, :3]) - 1) / 2, -1, 1)))
  print(f"[broadcast_vo] {len(T)} frames, f={K[0,0]:.0f}px, inliers median {np.median(inl):.0f} "
        f"(min {inl.min()}), per-frame rot median {np.median(angs):.2f} deg, total {total:.1f} deg -> {a.out}")

  if a.plot:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation

    # camera yaw/pitch relative to frame 0 (camera-frame euler of R_c0_from_ci)
    eul = np.array([Rotation.from_matrix(t[:3, :3].T @ T[0, :3, :3]).as_euler("yxz", degrees=True) for t in T])
    SURF, INK, INK2, GRID = "#1a1a19", "#ffffff", "#c3c2b7", "#383835"
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.8))
    fig.patch.set_facecolor(SURF)
    for ax, y, title in ((axs[0], eul[:, 0], "camera pan (yaw) vs frame 0, deg"),
                         (axs[1], inl, "homography inliers per frame pair")):
      ax.set_facecolor(SURF)
      ax.plot(np.arange(len(y)) + (0 if y is eul[:, 0] else 1), y, color="#3987e5", lw=2)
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
