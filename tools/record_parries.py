"""Record Buffon's saves as balls rolling out to Carvajal (the full move: save -> Carvajal -> cross).

The keeper (G1-Keeper-Parry-Flat) faces the recorded shots (env i gets shot i mod N), one per
episode, the ball left to roll for `--roll-s` after the motion. Every save (touched, not in the net)
is followed until it passes closest to the parry target (Carvajal's strike spot) while low; the
`--lead-s` of path before that point (+ a short tail) is saved, relative to that arrival point, with
velocity and spin: a rolling ball's path depends on its spin, so Carvajal's task (ReceiveCross)
replays these states exactly and the simulation reproduces the same roll.

  python tools/gl_run.py tools/record_parries.py --checkpoint-file <keeper model.pt> \
      --cross-file data/crosses/vazquez_shot2.npz --out outputs/eval/parries [--dump-states]

Output parries.npz: path_pos [N, L, 3] (x, y relative to the arrival point; z absolute), path_vel, path_angvel,
dt, lead_frames, arrive_dir [N, 3], arrive_err [N] (m from the target), env_ids [N], plus the
keeper's arrival points (env-local) for the scene placement. --dump-states also saves every env's
qpos (states_all.npz) + model.mjb, like eval_cross.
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

TASK = "G1-Keeper-Parry-Flat"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint-file", required=True)
  ap.add_argument("--motion-file", default="data/motions/buffon_save.npz")
  ap.add_argument("--cross-file", required=True, help="recorded shots (eval_cross crosses.npz)")
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--num-envs", type=int, default=512)
  ap.add_argument("--seed", type=int, default=11)
  ap.add_argument("--roll-s", type=float, default=3.5)
  ap.add_argument("--lead-s", type=float, default=1.0)
  ap.add_argument("--tail-s", type=float, default=0.3)
  ap.add_argument("--max-err", type=float, default=3.0, help="keep saves passing this close to the target")
  ap.add_argument("--dump-states", action="store_true")
  a = ap.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)

  cfg = load_env_cfg(a.task, play=True)
  agent = load_rl_cfg(a.task)
  cfg.scene.num_envs = a.num_envs
  cfg.seed = a.seed
  cmd_cfg = cfg.commands["motion"]
  cmd_cfg.motion_file = a.motion_file
  cmd_cfg.sampling_mode = "start"
  cmd_cfg.hold_at_end = True  # one save per episode, the ball keeps rolling after the motion
  cmd_cfg.cross_file = None  # the shots come from --cross-file below (every env)
  n_frames = np.load(a.motion_file)["joint_pos"].shape[0]
  cfg.episode_length_s = n_frames * cfg.decimation * cfg.sim.mujoco.timestep + a.roll_s
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = (load_runner_cls(a.task) or MjlabOnPolicyRunner)(venv, asdict(agent), device="cuda:0")
  runner.load(a.checkpoint_file, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  cmd = env.command_manager.get_term("motion")
  from eval_render_local import _use_recorded_crosses

  _use_recorded_crosses(cmd, env, a.cross_file)

  dt = env.step_dt
  T = int(round(cfg.episode_length_s / dt)) - 1
  org = env.scene.env_origins
  P, V, W, kicked = [], [], [], torch.zeros(a.num_envs, dtype=torch.bool, device="cuda:0")
  conceded = torch.zeros_like(kicked)
  qpos = [env.sim.data.qpos.detach().cpu().clone()] if a.dump_states else None
  obs = venv.get_observations()
  for _ in range(T):
    with torch.no_grad():
      obs, *_ = venv.step(policy(obs))
    d = cmd.ball.data
    P.append((d.root_link_pos_w - org).cpu())
    V.append(d.root_link_lin_vel_w.cpu())
    W.append(d.root_link_ang_vel_w.cpu())
    kicked |= cmd.kicked
    conceded |= cmd.conceded
    if qpos is not None:
      qpos.append(env.sim.data.qpos.detach().cpu().clone())
  P, V, W = torch.stack(P, 1).numpy(), torch.stack(V, 1).numpy(), torch.stack(W, 1).numpy()  # [N, T, 3]
  tgt = cmd.parry_target_m.cpu().numpy()
  k_save = int(round(cmd.t_contact / dt))
  L, tail = int(round(a.lead_s / dt)), int(round(a.tail_s / dt))
  saved = (kicked & ~conceded).cpu().numpy()
  keep, rows = [], {"path_pos": [], "path_vel": [], "path_angvel": [], "arrive_dir": [], "arrive_err": [],
                    "arrive_pos": [], "arrive_frame": []}
  for e in np.nonzero(saved)[0]:
    low = (P[e, :, 2] < 0.2) & (np.arange(T) > k_save + L // 2) & (np.arange(T) < T - tail)
    if not low.any():
      continue
    dist = np.linalg.norm(P[e, :, :2] - tgt[:2], axis=1)
    j = int(np.argmin(np.where(low, dist, np.inf)))
    sp = np.linalg.norm(V[e, j, :2])
    if dist[j] > a.max_err or sp < 0.8 or j - L < 0:
      continue
    s = slice(j - L, j + tail)
    rel = P[e, s] - P[e, j]
    rel[:, 2] = P[e, s, 2]  # heights stay absolute (on the grass); only x, y move with the receiver
    rows["path_pos"].append(rel)
    rows["path_vel"].append(V[e, s])
    rows["path_angvel"].append(W[e, s])
    rows["arrive_dir"].append(np.r_[V[e, j, :2] / sp, 0.0])
    rows["arrive_err"].append(dist[j])
    rows["arrive_pos"].append(P[e, j])
    rows["arrive_frame"].append(j)  # in this rollout (frame 0 = after the first step)
    keep.append(e)
  res = {"saved": int(saved.sum()), "conceded": int(conceded.sum()), "touched": int(kicked.sum()),
         "kept_parries": len(keep), "arrive_err_median_m": float(np.median(rows["arrive_err"])) if keep else None,
         "arrive_speed_median_mps": float(np.median([np.linalg.norm(v[L, :2]) for v in rows["path_vel"]])) if keep else None,
         "num_envs": a.num_envs, "parry_target_m": tgt.tolist()}
  if keep:
    np.savez(a.out / "parries.npz", **{k: np.array(v) for k, v in rows.items()}, env_ids=np.array(keep), dt=dt,
             lead_frames=L, parry_target_m=tgt, t_contact=cmd.t_contact)
  if qpos is not None:
    import mujoco

    mujoco.mj_saveModel(env.sim.mj_model, str(a.out / "model.mjb"), None)
    np.savez(a.out / "states_all.npz", qpos=torch.stack(qpos).numpy(), dt=dt, env_origins=org.cpu().numpy(),
             t_strike=cmd.t_contact, goal_center_m=cmd.goal_center_m.cpu().numpy(),
             goal_dir=cmd.goal_dir.cpu().numpy(), parry_target_m=tgt,
             # incoming shots, for the shot -> keeper hand-off (tools/handoff_xform.py)
             launch_pos=(cmd.launch_pos - org).cpu().numpy(), launch_vel=cmd.launch_vel.cpu().numpy(),
             launch_time=cmd.launch_time.cpu().numpy())
  (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
