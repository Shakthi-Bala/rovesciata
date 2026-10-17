"""Build the README charts (light + dark PNG of each) from the training logs and retarget data.

  third_party/mjlab/.venv/bin/python tools/make_readme_figures.py
Writes docs/media/fig_*_{light,dark}.png. Palette: validated categorical slots 1-2
(blue / orange) per theme; text in ink tokens, never series colours.
"""

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "media"
SCRATCH = Path("/scratch/sbalamurugan/tmp/claude-901049666/-home-sbalamurugan/95696528-a383-40ac-802e-91e5286a0828/scratchpad")

THEMES = {
  "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e7e6e2", c1="#2a78d6", c2="#eb6834"),
  "dark": dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", grid="#383835", c1="#3987e5", c2="#d95926"),
}
STEP_DT = 0.02  # mjlab tracking control step (s)


def run_dir(pattern):
  return sorted(glob.glob(str(ROOT / "logs/rsl_rl" / pattern)))[-1]


def scalar(pattern, tag="Train/mean_episode_length"):
  ea = EventAccumulator(run_dir(pattern), size_guidance={"scalars": 0})
  ea.Reload()
  ev = ea.Scalars(tag)
  return np.array([e.step for e in ev]), np.array([e.value for e in ev])


def smooth(y, w=50):
  if len(y) < w:
    return y
  k = np.ones(w) / w
  return np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def style(ax, t, xlabel=None, ylabel=None):
  ax.set_facecolor(t["surface"])
  for s in ax.spines.values():
    s.set_visible(False)
  ax.grid(True, axis="y", color=t["grid"], lw=1)
  ax.set_axisbelow(True)
  ax.tick_params(colors=t["ink2"], labelsize=9, length=0)
  if xlabel:
    ax.set_xlabel(xlabel, color=t["ink2"], fontsize=9)
  if ylabel:
    ax.set_ylabel(ylabel, color=t["ink2"], fontsize=9)


def title(fig, t, text, sub):
  fig.text(0.012, 0.965, text, color=t["ink"], fontsize=12.5, fontweight="bold", va="top")
  fig.text(0.012, 0.885, sub, color=t["ink2"], fontsize=9.5, va="top")


def legend(ax, t, items, loc="upper left", fig=None):
  from matplotlib.lines import Line2D

  h = [Line2D([0], [0], color=c, lw=6 if kind == "bar" else 2.5, solid_capstyle="round") for _, c, kind in items]
  if fig is not None:  # header legend, clear of the marks
    lg = fig.legend(h, [n for n, _, _ in items], loc="upper left", bbox_to_anchor=(0.005, 0.83), ncol=len(items),
                    frameon=False, fontsize=9, handlelength=1.2)
  else:
    lg = ax.legend(h, [n for n, _, _ in items], loc=loc, frameon=False, fontsize=9, handlelength=1.2)
  for txt in lg.get_texts():
    txt.set_color(t["ink2"])


def bars(ax, t, xs, vals, colors, fmt):
  b = ax.bar(xs, vals, width=0.5, color=colors, edgecolor=t["surface"], linewidth=2)
  for rect, v in zip(b, vals):
    ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), fmt(v), ha="center", va="bottom",
            color=t["ink"], fontsize=10, fontweight="bold")


def save(fig, name, theme):
  fig.savefig(OUT / f"{name}_{theme}.png", dpi=160, facecolor=fig.get_facecolor())
  plt.close(fig)


def fig_curriculum(t, theme):
  fig, ax = plt.subplots(figsize=(7.2, 3.6))
  fig.patch.set_facecolor(t["surface"])
  labels = ["0.8 s\nfrom scratch", "0.6 s\nfrom scratch", "0.7 s\nfrom 0.6 s", "0.8 s\nfrom 0.7 s"]
  vals = [0.0, 79.3, 88.7, 87.9]
  bars(ax, t, labels, vals, [t["c2"], t["c1"], t["c1"], t["c1"]], lambda v: f"{v:.0f}%" if v else "0%")
  style(ax, t, ylabel="episodes completed without a fall (%)")
  ax.set_ylim(0, 105)
  legend(ax, t, [("trained from scratch", t["c2"], "bar"), ("curriculum (warm start)", t["c1"], "bar")])
  fig.subplots_adjust(top=0.74, bottom=0.17, left=0.09, right=0.99)
  title(fig, t, "Curriculum turns 0% into 88% on the real-speed kick",
        "Success over 256 × 10 s evaluation episodes; label = airtime of the reference jump")
  save(fig, "fig_curriculum", theme)


def fig_training(t, theme):
  fig, ax = plt.subplots(figsize=(7.2, 3.6))
  fig.patch.set_facecolor(t["surface"])
  xa, ya = scalar("g1_tracking/*kick_air08_it10000")
  parts = [scalar("g1_tracking/*kick_air06_it10000"), scalar("g1_tracking/*kick_air07_ft_from_air06"),
           scalar("g1_tracking/*kick_air08_ft_from_air07")]
  xc = np.concatenate([p[0] for p in parts])
  yc = np.concatenate([p[1] for p in parts])
  ax.plot(xa, smooth(ya) * STEP_DT, color=t["c2"], lw=2, solid_capstyle="round")
  ax.plot(xc, smooth(yc) * STEP_DT, color=t["c1"], lw=2, solid_capstyle="round")
  for x, lab in ((10_000, "0.6 s → 0.7 s"), (15_000, "0.7 s → 0.8 s")):
    ax.axvline(x, color=t["ink2"], lw=1, alpha=0.5)
    ax.text(x + 150, 9.6, lab, color=t["ink2"], fontsize=8.5, va="top")
  ax.text(xa[-1] + 200, smooth(ya)[-1] * STEP_DT, f"{smooth(ya)[-1]*STEP_DT:.1f} s", color=t["ink"], fontsize=9, va="center")
  ax.text(xc[-1] + 200, smooth(yc)[-1] * STEP_DT, f"{smooth(yc)[-1]*STEP_DT:.1f} s", color=t["ink"], fontsize=9, va="center")
  style(ax, t, xlabel="PPO iteration (4096 parallel envs)", ylabel="mean episode length (s, max 10)")
  ax.set_ylim(0, 10.2)
  ax.set_xlim(0, xc[-1] * 1.07)
  legend(ax, t, [("real 0.8 s jump, from scratch", t["c2"], "line"),
                 ("curriculum 0.6 → 0.7 → 0.8 s", t["c1"], "line")], loc="center left")
  fig.subplots_adjust(top=0.74, bottom=0.15, left=0.09, right=0.99)
  title(fig, t, "Learning the bicycle kick: from scratch vs curriculum",
        "Episodes end when the robot falls or drifts from the reference; 10 s = ~8 consecutive kicks")
  save(fig, "fig_training", theme)


def fig_ball(t, theme):
  fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
  fig.patch.set_facecolor(t["surface"])
  runs = ["contact reward", "+ proximity\nreward"]
  bars(axs[0], t, runs, [19.5, 90.6], [t["c2"], t["c1"]], lambda v: f"{v:.1f}%")
  style(axs[0], t, ylabel="episodes with a foot-ball strike (%)")
  axs[0].set_ylim(0, 105)
  bars(axs[1], t, runs, [1.25, 6.65], [t["c2"], t["c1"]], lambda v: f"{v:.2f} m/s")
  style(axs[1], t, ylabel="ball speed toward goal (m/s)")
  axs[1].set_ylim(0, 8)
  legend(axs[0], t, [("sparse contact reward", t["c2"], "bar"), ("+ dense foot-ball proximity", t["c1"], "bar")], fig=fig)
  fig.subplots_adjust(top=0.68, bottom=0.15, left=0.09, right=0.99, wspace=0.3)
  title(fig, t, "Reward shaping: from near-misses to overhead strikes",
        "Stage 3 ball task, 5k PPO iterations each, 256 evaluation episodes")
  save(fig, "fig_ball", theme)


def fig_physics_root(t, theme):
  fps = 75.0
  raw = np.loadtxt(SCRATCH / "raw_75fps.csv", delimiter=",")
  fixed = np.loadtxt(ROOT / "data/retarget/kick_side_f6-92_static_75fps.csv", delimiter=",")
  info = json.loads((ROOT / "data/retarget/kick_side_f6-92_static_75fps_stats.json").read_text())["physics_root"]
  tt = np.arange(len(raw)) / fps
  fig, ax = plt.subplots(figsize=(7.2, 3.6))
  fig.patch.set_facecolor(t["surface"])
  ax.plot(tt, raw[:, 2], color=t["c2"], lw=2)
  ax.plot(tt, fixed[:, 2], color=t["c1"], lw=2)
  for f, lab in ((info["takeoff_frame"], "takeoff"), (info["kick_frame"], "strike")):
    ax.axvline(f / fps, color=t["ink2"], lw=1, alpha=0.5)
    ax.text(f / fps + 0.01, 1.42, lab, color=t["ink2"], fontsize=8.5, va="top")
  style(ax, t, xlabel="time (s, real speed)", ylabel="robot pelvis height (m)")
  ax.set_ylim(0, 1.45)
  legend(ax, t, [("monocular estimate (drifts, floats in run-up)", t["c2"], "line"),
                 ("physics-consistent root (contacts + ballistic flight)", t["c1"], "line")], loc="lower left")
  fig.subplots_adjust(top=0.74, bottom=0.15, left=0.09, right=0.99)
  title(fig, t, "Fixing monocular height drift with physics",
        "Run-up feet pinned to the ground; centre of mass on a gravity arc timed from the live broadcast")
  save(fig, "fig_physics_root", theme)


def fig_goals(t, theme):
  def m(pat):
    return json.loads(Path(sorted(glob.glob(str(ROOT / "outputs/eval" / pat)))[-1], "metrics.json").read_text())

  stages = [("\u2460 speed-only\nreward", m("goal6s_base")), ("\u2461 + aim / power\nrewards", m("goal6s_shots")),
            ("\u2462 + bouncy ball,\nfall penalty", m("*ball8_fallpen_single_kick")),
            ("\u2463 + hip guard\n(no leg twist)", m("*ball12_guard_landlie_single_kick"))]
  fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [2.5, 1.1]})
  fig.patch.set_facecolor(t["surface"])
  x = np.arange(len(stages))
  w = 0.38
  for off, key, col in ((-w / 2, "goal_rate", t["c1"]), (w / 2, "on_target_rate", t["c2"])):
    vals = [100 * st[key] for _, st in stages]
    b = axs[0].bar(x + off, vals, width=w, color=col, edgecolor=t["surface"], linewidth=2)
    for rect, v in zip(b, vals):
      axs[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height(), f"{v:.1f}%" if v < 10 else f"{v:.0f}%", ha="center",
                  va="bottom", color=t["ink"], fontsize=8.5, fontweight="bold")
  axs[0].set_xticks(x, [lab for lab, _ in stages], fontsize=8)
  style(axs[0], t, ylabel="share of single-kick episodes (%)")
  axs[0].set_ylim(0, 105)
  bars(axs[1], t, [lab.split()[0] for lab, _ in stages], [st["ball_goal_speed_max_mean"] for _, st in stages],
       [t["c1"]] * len(stages), lambda v: f"{v:.1f}")
  style(axs[1], t, ylabel="shot speed toward goal (m/s)")
  axs[1].set_ylim(0, 18)
  legend(axs[0], t, [("goals scored", t["c1"], "bar"), ("shots on target", t["c2"], "bar")], fig=fig)
  fig.subplots_adjust(top=0.70, bottom=0.17, left=0.08, right=0.99, wspace=0.25)
  title(fig, t, "Aiming the overhead kick: 0.8% \u2192 87% goals",
        "One real-speed kick per episode, goal 11 m behind the kicker; goals = simulated ball crossing the line")
  save(fig, "fig_goals", theme)


if __name__ == "__main__":
  OUT.mkdir(parents=True, exist_ok=True)
  plt.rcParams.update({"font.family": "DejaVu Sans"})
  import sys

  only = sys.argv[1:]  # e.g. `fig_goals` to rebuild one chart (the tensorboard ones are slow)
  for theme, t in THEMES.items():
    if only:
      for name in only:
        globals()[name](t, theme)
      continue
    fig_curriculum(t, theme)
    fig_training(t, theme)
    fig_ball(t, theme)
    fig_physics_root(t, theme)
    fig_goals(t, theme)
  print("wrote", sorted(p.name for p in OUT.glob("fig_*.png")))
