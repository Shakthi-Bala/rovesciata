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
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--cross-file", default=None,
                  help="incoming-ball tasks (G1-Shot-FirstTime-Flat): replay balls recorded from the previous "
                       "robot (its crosses.npz) instead of scripted ones; env i gets ball i mod N")
  ap.add_argument("--cmd", action="append", default=[], metavar="KEY=VALUE",
                  help="set a motion-command cfg field (JSON value), e.g. parry_sequential=true")
  ap.add_argument("--dump-states", action="store_true",
                  help="also save every env's qpos over the motion + model.mjb (for the joint render)")
  a = ap.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)

  cfg = load_env_cfg(a.task, play=True)
  agent = load_rl_cfg(a.task)
  cfg.scene.num_envs = a.num_envs
  cfg.seed = a.seed
  cmd_cfg = cfg.commands["motion"]
  cmd_cfg.motion_file = a.motion_file
  cmd_cfg.sampling_mode = "start"
  for kv in a.cmd:
    k, v = kv.split("=", 1)
    try:
      v = json.loads(v)
    except json.JSONDecodeError:
      pass
    setattr(cmd_cfg, k, v)
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = (load_runner_cls(a.task) or MjlabOnPolicyRunner)(venv, asdict(agent), device="cuda:0")
  runner.load(a.checkpoint_file, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  cmd = env.command_manager.get_term("motion")
  if a.cross_file:
    from eval_render_local import _use_recorded_crosses

    _use_recorded_crosses(cmd, env, a.cross_file)

  n = a.num_envs
  rec = torch.zeros(n, dtype=torch.bool, device="cuda:0")
  pos = torch.zeros(n, 3, device="cuda:0")
  vel = torch.zeros(n, 3, device="cuda:0")
  miss = torch.full((n,), float("nan"), device="cuda:0")
  arrive = torch.full((n,), float("nan"), device="cuda:0")
  kicked_any = torch.zeros(n, dtype=torch.bool, device="cuda:0")
  obs = venv.get_observations()
  T_motion = int(cmd.motion.time_step_total)
  steps = T_motion - 1 if a.dump_states else int((cmd.t_contact + 0.5) / env.step_dt)
  qpos = [env.sim.data.qpos.detach().cpu().clone()] if a.dump_states else None
  for _ in range(steps):
    with torch.no_grad():
      obs, *_ = venv.step(policy(obs))
    if qpos is not None:
      qpos.append(env.sim.data.qpos.detach().cpu().clone())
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
           target_dir=cmd.target_dir.cpu().numpy(), t_after=0.1,
           env_ids=torch.nonzero(rec).flatten().cpu().numpy())
  if qpos is not None:
    import mujoco

    mujoco.mj_saveModel(env.sim.mj_model, str(a.out / "model.mjb"), None)
    np.savez(a.out / "states_all.npz", qpos=torch.stack(qpos).numpy(), dt=env.step_dt,
             env_origins=env.scene.env_origins.cpu().numpy(), t_strike=cmd.t_contact,
             target_m=cmd.target_m.cpu().numpy(), ball_rest=cmd.ball_rest.cpu().numpy(),
             # incoming ball (all envs; meaningful for incoming-ball tasks): handoff_xform.py
             launch_pos=(cmd.launch_pos - env.scene.env_origins).cpu().numpy(),
             launch_vel=cmd.launch_vel.cpu().numpy(), launch_time=cmd.launch_time.cpu().numpy(),
             contact_point_m=cmd.contact_point_m.cpu().numpy(),
             # ReceiveCross (Carvajal on recorded parries): which parry and rotation each env got
             **({"path_idx": cmd.path_idx.cpu().numpy(), "path_yaw": cmd.yaw.cpu().numpy(), "lead_frames": cmd.lead}
                if hasattr(cmd, "path_idx") else {}))
  (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
