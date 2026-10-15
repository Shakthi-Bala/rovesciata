"""Pick ONE person's bounding-box track from a multi-person clip, for GVHMR.

GVHMR's demo keeps the *longest* YOLO track, which in broadcast footage is often not the
player we want. This tool splits that step:

  detect: YOLOv8 + ByteTrack over the clip -> tracks.json + a contact sheet with track IDs
  select: stitch the chosen track IDs (optionally per frame range) into one box per frame,
          interpolate gaps, smooth, and write GVHMR's preprocess/bbx.pt so its demo skips
          its own tracker.

Run in the GVHMR env (needs GPU for speed, CPU works for short clips):
  python tools/select_track.py detect --video data/clips/kick_side.mp4 --out outputs/track/kick_side
  python tools/select_track.py select --out outputs/track/kick_side --ids 3,17 \
      [--ranges 3:0-60,17:61-92] [--start 20 --end 92] --gvhmr-out <gvhmr output_dir>
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

YOLO_CKPT = "third_party/GVHMR/inputs/checkpoints/yolo/yolov8x.pt"


def detect(a):
  import cv2
  from ultralytics import YOLO

  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  yolo = YOLO(YOLO_CKPT)
  frames, tracks = [], []
  results = yolo.track(a.video, conf=a.conf, classes=0, persist=True, stream=True, verbose=False,
                       tracker="bytetrack.yaml", device=a.device)
  for fi, r in enumerate(results):
    dets = []
    if r.boxes.id is not None:
      for tid, xyxy, c in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        dets.append({"id": tid, "xyxy": [round(v, 1) for v in xyxy], "conf": round(c, 3)})
    tracks.append(dets)
    frames.append(r.orig_img)
  (out / "tracks.json").write_text(json.dumps({"video": a.video, "num_frames": len(tracks), "frames": tracks}))

  # Summary: frame span + mean box height per id.
  span = defaultdict(list)
  for fi, dets in enumerate(tracks):
    for d in dets:
      span[d["id"]].append((fi, d["xyxy"][3] - d["xyxy"][1]))
  summary = {tid: {"first": v[0][0], "last": v[-1][0], "n": len(v), "mean_h": round(float(np.mean([h for _, h in v])), 1)}
             for tid, v in sorted(span.items())}
  (out / "track_summary.json").write_text(json.dumps(summary, indent=1))
  for tid, s in summary.items():
    print(f"id {tid:3d}: frames {s['first']:3d}-{s['last']:3d} (n={s['n']:3d}) mean box h {s['mean_h']}")

  # Contact sheet: every `step` frames, boxes + ids drawn, downscaled.
  rng = np.random.default_rng(0)
  colors = {tid: tuple(int(c) for c in rng.integers(64, 255, 3)) for tid in summary}
  tiles = []
  for fi in range(0, len(frames), a.step):
    img = frames[fi].copy()
    for d in tracks[fi]:
      x0, y0, x1, y1 = map(int, d["xyxy"])
      cv2.rectangle(img, (x0, y0), (x1, y1), colors[d["id"]], 3)
      cv2.putText(img, str(d["id"]), (x0, max(30, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, colors[d["id"]], 4)
    cv2.putText(img, f"f{fi}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 5)
    tiles.append(cv2.resize(img, (640, 360)))
  cols = 4
  while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
  sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
  cv2.imwrite(str(out / "tracks_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
  print(f"[select_track] wrote {out}/tracks.json, track_summary.json, tracks_sheet.jpg")


def select(a):
  import torch

  out = Path(a.out)
  data = json.loads((out / "tracks.json").read_text())
  n = data["num_frames"]
  start, end = a.start, (a.end if a.end is not None else n - 1)
  ids = [int(i) for i in a.ids.split(",")]
  ranges = {}
  if a.ranges:
    for item in a.ranges.split(","):
      tid, fr = item.split(":")
      lo, hi = fr.split("-")
      ranges.setdefault(int(tid), []).append((int(lo), int(hi)))

  box = np.full((n, 4), np.nan)
  for fi, dets in enumerate(data["frames"]):
    for d in dets:
      tid = d["id"]
      if tid not in ids:
        continue
      if tid in ranges and not any(lo <= fi <= hi for lo, hi in ranges[tid]):
        continue
      if np.isnan(box[fi, 0]):
        box[fi] = d["xyxy"]
      else:  # two chosen ids overlap in time -> keep the union
        box[fi, :2] = np.minimum(box[fi, :2], d["xyxy"][:2])
        box[fi, 2:] = np.maximum(box[fi, 2:], d["xyxy"][2:])
  box = box[start:end + 1]
  have = ~np.isnan(box[:, 0])
  if not have.any():
    raise SystemExit("no boxes for the chosen ids in that range")
  missing = np.where(~have)[0]
  t = np.arange(len(box))
  for k in range(4):  # linear interpolation, edge hold
    box[:, k] = np.interp(t, t[have], box[have, k])
  # Same smoothing as GVHMR's tracker (2x moving average, window 5).
  for _ in range(2):
    pad = np.pad(box, ((2, 2), (0, 0)), mode="edge")
    box = np.stack([pad[i:i + len(box)] for i in range(5)]).mean(0)
  print(f"[select_track] frames {start}-{end}: {have.sum()} detected, {len(missing)} interpolated {missing.tolist()[:20]}")

  bbx_xyxy = torch.from_numpy(box).float()
  np.save(out / "bbx_xyxy.npy", box)
  meta = {"start": start, "end": end, "ids": ids, "ranges": ranges, "interpolated": missing.tolist()}
  (out / "selection.json").write_text(json.dumps(meta, indent=1))
  if a.gvhmr_out:
    import sys

    sys.path.insert(0, "third_party/GVHMR")
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy

    bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
    pre = Path(a.gvhmr_out) / "preprocess"
    pre.mkdir(parents=True, exist_ok=True)
    torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": bbx_xys}, pre / "bbx.pt")
    print(f"[select_track] wrote {pre/'bbx.pt'}")


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest="cmd", required=True)
  d = sub.add_parser("detect")
  d.add_argument("--video", required=True)
  d.add_argument("--out", required=True)
  d.add_argument("--conf", type=float, default=0.25)
  d.add_argument("--step", type=int, default=6)
  d.add_argument("--device", default="0")
  s = sub.add_parser("select")
  s.add_argument("--out", required=True)
  s.add_argument("--ids", required=True)
  s.add_argument("--ranges")
  s.add_argument("--start", type=int, default=0)
  s.add_argument("--end", type=int)
  s.add_argument("--gvhmr-out")
  a = ap.parse_args()
  {"detect": detect, "select": select}[a.cmd](a)
