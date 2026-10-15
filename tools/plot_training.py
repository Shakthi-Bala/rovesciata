"""Plot training curves from an rsl_rl/mjlab tensorboard run dir to a PNG (for Discord updates).

Small multiples, one metric per panel (no shared/dual axes): mean reward, episode length,
then the tracking-error metrics. Dark surface since Discord is usually viewed dark.

  third_party/mjlab/.venv/bin/python tools/plot_training.py --run-dir logs/rsl_rl/g1_tracking/<run> --out curves.png
"""

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SURFACE, INK, INK2, GRID = "#1a1a19", "#ffffff", "#c3c2b7", "#383835"
SERIES = "#3987e5"  # categorical slot 1, dark-mode step

PREFERRED = [r"Train/mean_reward$", r"Train/mean_episode_length$"]
ERRORS = r"(Metrics|Episode).*error"  # tracking errors logged by the motion command


def pick_tags(tags: list[str], max_panels: int) -> list[str]:
  out = [t for p in PREFERRED for t in tags if re.search(p, t)]
  out += sorted(t for t in tags if re.search(ERRORS, t, re.I) and t not in out)
  return out[:max_panels]


def smooth(y: np.ndarray, frac: float = 0.02) -> np.ndarray:
  w = max(1, int(len(y) * frac))
  if w == 1:
    return y
  k = np.ones(w) / w
  pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
  return np.convolve(pad, k, mode="valid")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run-dir", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--max-panels", type=int, default=8)
  a = ap.parse_args()

  ea = EventAccumulator(a.run_dir, size_guidance={"scalars": 0})
  ea.Reload()
  tags = ea.Tags()["scalars"]
  chosen = pick_tags(tags, a.max_panels)
  if not chosen:
    print(f"[plot_training] no matching scalar tags in {a.run_dir}; available: {tags[:40]}")
    return

  n = len(chosen)
  cols = 2 if n > 1 else 1
  rows = math.ceil(n / cols)
  plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
  fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 2.6 * rows), squeeze=False)
  fig.patch.set_facecolor(SURFACE)
  for ax, tag in zip(axes.flat, chosen):
    ev = ea.Scalars(tag)
    x = np.array([e.step for e in ev])
    y = np.array([e.value for e in ev])
    ax.set_facecolor(SURFACE)
    ax.plot(x, y, color=SERIES, lw=1, alpha=0.3)
    ax.plot(x, smooth(y), color=SERIES, lw=2)
    ax.set_title(tag, color=INK, fontsize=10, loc="left")
    ax.annotate(f"{y[-1]:.3g}", (x[-1], smooth(y)[-1]), xytext=(4, 0), textcoords="offset points",
                color=INK2, fontsize=9, va="center")
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
      s.set_visible(False)
    ax.set_xlabel("iteration", color=INK2, fontsize=8)
  for ax in list(axes.flat)[n:]:
    ax.set_visible(False)
  fig.suptitle(Path(a.run_dir).name, color=INK, fontsize=11, x=0.01, ha="left")
  fig.tight_layout()
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(a.out, dpi=120, facecolor=SURFACE)
  print(f"[plot_training] wrote {a.out} ({n} panels)")


if __name__ == "__main__":
  main()
