"""Hand-off evaluation: kick policy until `switch_s`, then the landing policy, on the full
kick -> landing -> get-up motion (one pass from frame 0, normal terminations).

The landing policy was trained on the plain tracking task, whose actor observation is the ball
task's minus the trailing ball terms. Observations only contain the *current* reference state,
so a policy trained on the landing segment alone can take over mid-motion.

  python tools/gl_run.py tools/eval_composed.py --kick-ckpt <ball model.pt> --land-ckpt <landing model.pt> \
      --motion-file data/motions/kick_with_landing.npz --switch-s 1.10 --output-dir outputs/eval/composed
"""

import json
from dataclasses import asdict
from pathlib import Path

import mediapy
import numpy as np
import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = "G1-Kick-Ball-Flat"


def mlp_actor(ckpt: str, device: str):
  """Deterministic rsl_rl actor (normaliser eps 1e-2, ELU MLP) from a checkpoint's actor_state_dict."""
  sd = torch.load(ckpt, map_location=device, weights_only=False)["actor_state_dict"]
  layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
  W = [sd[f"mlp.{i}.weight"] for i in layers]
  B = [sd[f"mlp.{i}.bias"] for i in layers]
  mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
  n_in = W[0].shape[1]

  def act(obs):
    x = obs["actor"][:, :n_in]
    x = (x - mean) / (std + 1e-2)
    for i, (w, b) in enumerate(zip(W, B)):
      x = x @ w.T + b
      if i < len(W) - 1:
        x = torch.nn.functional.elu(x)
    return x

  return act, n_in


def main(kick_ckpt: str, land_ckpt: str, motion_file: str, output_dir: str, switch_s: float = 1.10,
         num_envs: int = 256, device: str = "cuda:0", seed: int = 7, render_env: int = 0):
  """Args:
    switch_s: Motion time at which control passes from the kick to the landing policy.
  """
  configure_torch_backends()
  out = Path(output_dir)
  out.mkdir(parents=True, exist_ok=True)
  cfg = load_env_cfg(TASK)
  mc = cfg.commands["motion"]
  mc.motion_file = str(Path(motion_file).resolve())
  mc.sampling_mode = "start"
  mc.hold_at_end = True
  n_frames = np.load(mc.motion_file)["joint_pos"].shape[0]
  cfg.episode_length_s = n_frames * cfg.decimation * cfg.sim.mujoco.timestep
  cfg.events.pop("push_robot", None)
  cfg.scene.num_envs, cfg.seed = num_envs, seed
  cfg.viewer.env_idx, cfg.viewer.width, cfg.viewer.height = render_env, 960, 540
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
  agent = load_rl_cfg(TASK)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent), device=device)
  runner.load(kick_ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
  kick = runner.get_inference_policy(device=device)
  land, land_in = mlp_actor(land_ckpt, device)
  print(f"[composed] landing actor uses the first {land_in} actor observations; switch at {switch_s:.2f} s")

  command = env.command_manager.get_term("motion")
  switch_step = int(round(switch_s / env.step_dt))
  done = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fell = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fall_t = torch.full((num_envs,), float("nan"), device=device)
  kicked = torch.zeros(num_envs, dtype=torch.bool, device=device)
  frames = [env.render()]
  obs = venv.get_observations()
  for step in range(n_frames + 5):
    with torch.no_grad():
      obs, _, dones, _ = venv.step(kick(obs) if step < switch_step else land(obs))
    term = env.termination_manager.terminated & ~done
    fall_t = torch.where(term, torch.full_like(fall_t, (step + 1) * env.step_dt), fall_t)
    fell |= term
    kicked |= command.kicked & ~done
    done |= dones.bool()
    if not bool(done[render_env]):
      frames.append(env.render())
    if done.all():
      break
  ft = fall_t[fell].cpu().numpy()
  edges = [0, 0.5, 0.9, 1.1, 1.4, 2.0, 2.6, 3.2]
  metrics = {
    "switch_s": switch_s,
    "completed_rate": float((~fell).float().mean()),
    "kick_contact_rate": float(kicked.float().mean()),
    "fall_time_median_s": float(np.median(ft)) if len(ft) else None,
    "fall_time_hist": dict(zip([f"{a}-{b}s" for a, b in zip(edges[:-1], edges[1:])],
                               np.histogram(ft, bins=edges)[0].tolist())) if len(ft) else {},
    "render_env_completed": bool(~fell[render_env]),
  }
  mediapy.write_video(out / "rollout.mp4", frames, fps=round(1 / env.step_dt))
  (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
  print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
  tyro.cli(main)
