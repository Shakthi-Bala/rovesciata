"""Build the README GIFs (run in the GVHMR env: needs cv2 + torch).

  /scratch/$USER/envs/gvhmr/bin/python tools/make_readme_gifs.py
docs/media/hero.gif: broadcast replay | GVHMR 3D body | G1 retarget | G1 physics + ball,
  synchronised at the replay's ~3x slow motion (87 frames).
docs/media/sim_real_speed.gif: one real-speed physics kick cycle with the ball (0.8 s airtime policy).
docs/media/goal_cycles.gif (--cycles): the Blender Cycles render of a scoring kick.
"""

import glob
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "media"
FF = str(Path.home() / "miniconda3/envs/cv/bin/ffmpeg")
NAME = "kick_side_f6-92_static"
GV = ROOT / "outputs/gvhmr" / NAME
S = 300  # panel size (px)


POLICY = "ball12_guard_landlie"  # hip-guarded policy (no leg twist), kick -> land -> lie
MOTION_STEPS = 132  # kick_land_lie_75fps: 2.65 s at 50 Hz
GOAL_END = 93  # goalcam_ball12: ball hits the back net at ~frame 84; stop before the rebound


def read(path):
  cap, fr = cv2.VideoCapture(str(path)), []
  while True:
    ok, f = cap.read()
    if not ok:
      return fr
    fr.append(f)


def follow_crop(frames, boxes, scale=1.6):
  """Square crop following the tracked person (smoothed box centre, fixed size)."""
  c = (boxes[:, :2] + boxes[:, 2:]) / 2
  k = np.ones(9) / 9
  c = np.stack([np.convolve(np.pad(c[:, i], 4, mode="edge"), k, mode="valid") for i in range(2)], 1)
  h, w = frames[0].shape[:2]
  extent = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
  side = min(int(scale * np.percentile(extent, 90)), h, w)  # must fit the frame (else negative slice)
  out = []
  for f, (cx, cy) in zip(frames, c):
    x0 = int(np.clip(cx - side / 2, 0, w - side)); y0 = int(np.clip(cy - side / 2, 0, h - side))
    out.append(cv2.resize(f[y0:y0 + side, x0:x0 + side], (S, S), interpolation=cv2.INTER_AREA))
  return out


def center_crop(frames, frac=0.9, dy=0.0):
  """Square centre crop of side frac*height (shifted by dy*height)."""
  out = []
  for f in frames:
    h, w = f.shape[:2]
    side = min(int(h * frac), h, w)
    x0 = (w - side) // 2; y0 = int(np.clip((h - side) // 2 + dy * h, 0, h - side))
    out.append(cv2.resize(f[y0:y0 + side, x0:x0 + side], (S, S), interpolation=cv2.INTER_AREA))
  return out


def resample(frames, n):
  idx = np.round(np.linspace(0, len(frames) - 1, n)).astype(int)
  return [frames[i] for i in idx]


def label(img, text):
  bar = np.full((34, img.shape[1], 3), 24, np.uint8)
  cv2.putText(bar, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
  return np.vstack([img, bar])


def to_gif(frames, path, fps, width):
  tmp = OUT / "_tmp.mp4"
  h, w = frames[0].shape[:2]
  vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
  for f in frames:
    vw.write(f)
  vw.release()
  pal = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a"
  subprocess.run([FF, "-loglevel", "error", "-y", "-i", str(tmp), "-vf", pal, "-loop", "0", str(path)], check=True)
  tmp.unlink()
  print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  boxes = torch.load(GV / "preprocess/bbx.pt")["bbx_xyxy"].numpy()
  n = len(boxes)  # 87 frames = 3.48 s of 3x slow-mo replay
  broadcast = follow_crop(read(GV / "0_input_video.mp4"), boxes)
  mesh = follow_crop(read(GV / "1_incam.mp4"), boxes)
  retarget = center_crop(read(ROOT / f"data/retarget/{NAME}_75fps.mp4"), frac=0.9, dy=0.0)
  ev = sorted(glob.glob(str(ROOT / f"outputs/eval/*{POLICY}")))[-1]
  sim = read(Path(ev) / "rollout.mp4")
  cycle = int(round(1.16 / 0.02))  # one kick cycle at 50 Hz
  sim = center_crop(resample(sim[: cycle + 1], n), frac=0.9, dy=0.0)
  panels = [("broadcast replay (UEFA)", broadcast), ("GVHMR 3D body", mesh),
            ("G1 retarget (kinematic)", retarget), ("G1 RL policy + ball (physics)", sim)]
  frames = []
  for i in range(n):
    row = [label(p[i], t) for t, p in panels]
    sep = np.full((row[0].shape[0], 4, 3), 24, np.uint8)
    frames.append(np.hstack(sum(([r, sep] for r in row), [])[:-1]))
  frames += [frames[-1]] * 6  # brief hold before looping
  to_gif(frames, OUT / "hero.gif", fps=10, width=880)

  r8 = read(Path(ev) / "rollout.mp4")
  start = MOTION_STEPS  # second loop of the motion (robot already in rhythm)
  r8 = r8[start:start + MOTION_STEPS + 10]
  h, w = r8[0].shape[:2]
  ch, cw = int(h * 0.78), int(h * 0.78 * 16 / 9)  # zoom on the robots, keep the overhead strike in frame
  y0, x0 = int(h * 0.10), (w - cw) // 2
  r8 = [cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (560, 315), interpolation=cv2.INTER_AREA) for f in r8]
  to_gif(r8, OUT / "sim_real_speed.gif", fps=20, width=480)


def goal_gif():
  """Side-on single-kick goal (tools/eval_render_local.py --single-kick --goal-cam, a scoring env)."""
  fr = read(ROOT / "outputs/eval/goalcam_ball12/rollout.mp4")
  h, w = fr[0].shape[:2]
  fr = [cv2.resize(f[int(h * 0.14):int(h * 0.92)], (640, int(640 * 0.78 * h / w)), interpolation=cv2.INTER_AREA)
        for f in fr[:GOAL_END:3]]  # 50 Hz -> ~1.5x real time at 25 fps
  fr += [fr[-1]] * 10
  to_gif(fr, OUT / "goal.gif", fps=25, width=640)


def cycles_gif(name="goal_cycles", width=720, hold=12):
  """Blender Cycles render (slurm/blender_render.sbatch) -> docs/media/<name>.gif, last frame held."""
  src = ROOT / "outputs/blender" / name
  frames = sorted(src.glob("frame_*.png"))
  pal = (f"scale={width}:-1:flags=lanczos,tpad=stop_mode=clone:stop={hold},split[a][b];"
         "[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")  # crowd noise
  # error-diffusion dithering made the stands ~2x bigger
  path = OUT / f"{name}.gif"
  subprocess.run([FF, "-loglevel", "error", "-y", "-framerate", "25", "-i", str(src / "frame_%04d.png"), "-vf", pal,
                  "-loop", "0", str(path)], check=True)
  print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
  import sys

  if "--cycles" in sys.argv:
    cycles_gif()
  else:
    goal_gif() if "--goal-only" in sys.argv else (main(), goal_gif())
