"""Evaluate the crosser (G1-Cross-Ball-Flat) and save the crosses it delivers.

Every env starts at the beginning of Carvajal's motion; 0.1 s after the strike the ball state is
recorded relative to the delivery target (the bicycle-kick strike point): position, velocity,
the target direction and the predicted closest approach / arrival time. eval_render_local.py
--cross-file replays these crosses into the bicycle-kick task.

  python tools/gl_run.py tools/eval_cross.py --checkpoint-file <model.pt> \
      --motion-file data/motions/cross_carvajal.npz --out outputs/eval/cross1
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "G1-Cross-Ball-Flat"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint-file", required=True)
  ap.add_argument("--motion-file", required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--num-envs", type=int, default=256)
  ap.add_argument("--seed", type=int, default=7)
  a = ap.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)

  cfg = load_env_cfg(TASK, play=True)
  agent = load_rl_cfg(TASK)
  cfg.scene.num_envs = a.num_envs
  cfg.seed = a.seed
  cmd_cfg = cfg.commands["motion"]
  cmd_cfg.motion_file = a.motion_file
  cmd_cfg.sampling_mode = "start"
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent), device="cuda:0")
  runner.load(a.checkpoint_file, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  cmd = env.command_manager.get_term("motion")

  n = a.num_envs
  rec = torch.zeros(n, dtype=torch.bool, device="cuda:0")
  pos = torch.zeros(n, 3, device="cuda:0")
  vel = torch.zeros(n, 3, device="cuda:0")
  miss = torch.full((n,), float("nan"), device="cuda:0")
  arrive = torch.full((n,), float("nan"), device="cuda:0")
  kicked_any = torch.zeros(n, dtype=torch.bool, device="cuda:0")
  obs = venv.get_observations()
  steps = int((cmd.t_contact + 0.5) / env.step_dt)
  for _ in range(steps):
    with torch.no_grad():
      obs, *_ = venv.step(policy(obs))
    kicked_any |= cmd.kicked
    t = cmd.motion_time()
    now = ~rec & cmd.kicked & (t >= cmd.t_contact + 0.1)
    if now.any():
      p = cmd.ball.data.root_link_pos_w - env.scene.env_origins
      m, tt = cmd.predict_delivery()
      pos[now] = p[now] - cmd.target_m
      vel[now] = cmd.ball.data.root_link_lin_vel_w[now]
      miss[now] = m[now]
      arrive[now] = (tt + (t - cmd.t_contact))[now]
      rec |= now
  ok = rec.cpu().numpy()
  res = {
    "kick_rate": float(kicked_any.float().mean()),
    "delivered": int(ok.sum()),
    "miss_median_m": float(np.nanmedian(miss.cpu().numpy())),
    "miss_lt_1m": float(np.nanmean(miss.cpu().numpy() < 1.0)),
    "arrival_median_s": float(np.nanmedian(arrive.cpu().numpy())),
    "ball_speed_median_mps": float(np.median(vel[rec].norm(dim=-1).cpu().numpy())) if ok.any() else None,
    "target_dir": cmd.target_dir.tolist(),
  }
  np.savez(a.out / "crosses.npz", pos_rel=pos[rec].cpu().numpy(), vel=vel[rec].cpu().numpy(),
           miss=miss[rec].cpu().numpy(), arrive=arrive[rec].cpu().numpy(),
           target_dir=cmd.target_dir.cpu().numpy(), t_after=0.1)
  (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
