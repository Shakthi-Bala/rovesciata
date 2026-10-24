"""One env of an eval_cross.py --dump-states rollout (states_all.npz, every env) as the single-env
dump tools/export_blender_scene.py reads (states.npz + model.mjb), for the joint renders.

  python tools/extract_env.py outputs/eval/<run> <env> [--out outputs/eval/<run>_env<env>]
"""

import argparse
import shutil
from pathlib import Path

import numpy as np


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("run", type=Path)
  ap.add_argument("env", type=int)
  ap.add_argument("--out", type=Path, default=None)
  a = ap.parse_args()
  out = a.out or a.run.parent / f"{a.run.name}_env{a.env}"
  out.mkdir(parents=True, exist_ok=True)
  S = np.load(a.run / "states_all.npz")
  np.savez(out / "states.npz", qpos=S["qpos"][:, a.env], dt=S["dt"], env_origin=S["env_origins"][a.env])
  shutil.copy(a.run / "model.mjb", out / "model.mjb")
  print(f"[extract_env] env {a.env}: {S['qpos'].shape[0]} frames -> {out}")


if __name__ == "__main__":
  main()
