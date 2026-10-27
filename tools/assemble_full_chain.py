"""Assemble the whole move as one continuous chain of ball hand-offs (blender_render --actors):

  Ronaldo's cut-back -> Vazquez's first-time shot -> Buffon's save, parried out ->
  the ball rolls to Carvajal -> his cut-back cross -> Ronaldo's bicycle kick -> goal

Every robot is placed in the frame of the robot it passes to, composed down to the kicker (the
master frame, whose goal is *the* goal): pass -> shot and shot -> keeper and Carvajal -> kicker by
tools/handoff_xform.py, keeper -> Carvajal by the rotation/translation ReceiveCrossCommand applied
to the recorded parry. Buffon's own goal then lands near the kicker's but not exactly on it (the
parry passes ~1 m from Carvajal's spot, at a slightly different angle): for each candidate chain
the mismatch is measured and the best one is kept. During the kick Buffon stands on the real goal
line (one held pose of his set position), placed on the kicker's goal.

  python tools/assemble_full_chain.py --chain outputs/eval/full_move2 --pass-dir outputs/eval/full_move/pass \
      --shot-dir outputs/eval/full_move/shot --zidane outputs/eval/zidane2_states --out outputs/eval/full_move2/actors.json

Inputs in --chain: keeper/ (record_parries --dump-states), carvajal/ (eval_cross --dump-states on
the parries, sequential), candidates.json (from slurm/full_move_chain2.sbatch: kicker env + traced
carvajal/keeper/shot/pass envs), kick_<k>/ (eval_render_local --dump-states of each candidate),
and per-env Blender exports made by the sbatch.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent


def yaw_R(yaw):
  c, s = math.cos(yaw), math.sin(yaw)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def compose(A, B):
  """(A o B): first B, then A; transforms are (R, t)."""
  return np.asarray(A[0]) @ np.asarray(B[0]), np.asarray(A[0]) @ np.asarray(B[1]) + np.asarray(A[1])


def handoff(sender, sender_env, receiver, receiver_env, out):
  cmd = [sys.executable, str(TOOLS / "handoff_xform.py"), "--sender", str(sender), "--sender-env", str(sender_env),
         "--receiver", str(receiver), "--out", str(out)]
  if receiver_env is not None:
    cmd += ["--receiver-env", str(receiver_env)]
  subprocess.run(cmd, check=True, capture_output=True)
  return json.loads(Path(out).read_text())


def keeper_to_carvajal(chain: Path, keeper_env: int, carv_env: int):
  """Carvajal's ReceiveCross replayed parry p (of keeper env e): ball_C.xy = Rot(yaw)(ball_B.xy - A.xy)
  + cp.xy, heights unchanged. Time: matched on the ball trajectories after his launch."""
  P = np.load(chain / "keeper" / "parries.npz")
  KS = np.load(chain / "keeper" / "states_all.npz")
  CS = np.load(chain / "carvajal" / "states_all.npz")
  p = int(CS["path_idx"][carv_env])
  assert int(P["env_ids"][p]) == keeper_env, (P["env_ids"][p], keeper_env)
  yaw = float(CS["path_yaw"][carv_env])
  R = yaw_R(yaw)
  A = np.asarray(P["arrive_pos"][p], float)
  cp = np.asarray(CS["contact_point_m"], float)
  t = cp - R @ A
  t[2] = 0.0
  bB = KS["qpos"][:, keeper_env, 36:39] - KS["env_origins"][keeper_env]
  bC = CS["qpos"][:, carv_env, 36:39] - CS["env_origins"][carv_env]
  L = int(P["lead_frames"])
  launch_c = float(CS["launch_time"][carv_env]) / float(CS["dt"])
  est = int(P["arrive_frame"][p]) - L + 1 - int(round(launch_c))
  f0 = int(np.ceil(launch_c)) + 1

  def gap(k0):
    f = np.arange(f0, f0 + 8)
    f = f[(k0 + f >= 0) & (k0 + f < len(bB)) & (f < len(bC))]
    return float(np.mean(np.linalg.norm(bB[k0 + f] @ R.T + t - bC[f], axis=1))) if len(f) else np.inf

  k0 = min(range(est - 3, est + 4), key=gap)
  return (R, t), k0, gap(k0), launch_c, float(P["arrive_err"][p])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--chain", type=Path, required=True)
  ap.add_argument("--pass-dir", type=Path, required=True)
  ap.add_argument("--shot-dir", type=Path, required=True)
  ap.add_argument("--zidane", type=Path, default=None)
  ap.add_argument("--zidane-pitch", type=float, nargs=2, default=(-45.0, -37.5))
  ap.add_argument("--keeper-face-s", type=float, default=2.3)
  ap.add_argument("--out", type=Path, required=True)
  a = ap.parse_args()
  C = a.chain
  cands = json.loads((C / "candidates.json").read_text())

  best = None
  for c in cands:
    kd = C / f"kick_{c['kick_env']}"
    if not (kd / "states.npz").exists():
      continue
    X_ps = handoff(a.pass_dir, c["pass_env"], a.shot_dir / "states_all.npz", c["shot_env"], C / f"x_ps_{c['kick_env']}.json")
    X_sb = handoff(a.shot_dir, c["shot_env"], C / "keeper" / "states_all.npz", c["keeper_env"], C / f"x_sb_{c['kick_env']}.json")
    X_bc, k0_bc, gap_bc, launch_c, arr_err = keeper_to_carvajal(C, c["keeper_env"], c["carv_env"])
    X_ck = handoff(C / "carvajal", c["carv_env"], kd / "states.npz", None, C / f"x_ck_{c['kick_env']}.json")
    K = np.load(kd / "states.npz")
    T_ck = (X_ck["R"], X_ck["t"])
    T_bk = compose(T_ck, X_bc)
    # Buffon's goal (his task's frame) vs the kicker's goal, both in the kicker's frame
    KS = np.load(C / "keeper" / "states_all.npz")
    gb_c, gb_d = np.asarray(KS["goal_center_m"], float), np.asarray(KS["goal_dir"], float)
    gc, gd = np.asarray(K["goal_center_m"], float), np.asarray(K["goal_dir"], float)
    gb_c_k = T_bk[0] @ gb_c + T_bk[1]
    gb_d_k = T_bk[0] @ gb_d
    d_pos = float(np.linalg.norm((gb_c_k - gc)[:2]))
    d_ang = float(np.degrees(abs(math.atan2(gb_d_k[1], gb_d_k[0]) - math.atan2(gd[1], gd[0]))) % 360)
    d_ang = min(d_ang, 360 - d_ang)
    score = d_pos + 0.1 * d_ang
    print(f"[chain] kick {c['kick_env']}: Buffon's goal {d_pos:.2f} m / {d_ang:.1f} deg from the kicker's; "
          f"gaps pass->shot {X_ps['ball_gap_m']:.2f}, shot->keeper {X_sb['ball_gap_m']:.2f}, "
          f"keeper->Carvajal {gap_bc:.2f}, Carvajal->kicker {X_ck['ball_gap_m']:.2f} m; parry {arr_err:.2f} m from his spot")
    if best is None or score < best[0]:
      best = (score, c, X_ps, X_sb, X_bc, k0_bc, X_ck, T_bk, d_pos, d_ang, launch_c,
              [X_ps["ball_gap_m"], X_sb["ball_gap_m"], gap_bc, X_ck["ball_gap_m"]])
  if best is None:
    raise SystemExit("no candidate with a kicker dump")
  _, c, X_ps, X_sb, X_bc, k0_bc, X_ck, T_bk, d_pos, d_ang, launch_c, gaps = best
  kd = C / f"kick_{c['kick_env']}"
  K = np.load(kd / "states.npz")
  dt = float(K["dt"])
  T_ck = (np.asarray(X_ck["R"]), np.asarray(X_ck["t"]))
  T_sk = compose(T_bk, (X_sb["R"], X_sb["t"]))
  T_pk = compose(T_sk, (X_ps["R"], X_ps["t"]))

  # timeline (scene frame = actor frame + 1 + start): one continuous take
  s_pass = 0
  s_shot = s_pass + X_ps["k0"]
  s_keep = s_shot + X_sb["k0"]
  s_carv = s_keep + k0_bc
  k0 = s_carv + X_ck["k0"]
  T_kick = len(K["qpos"])
  end = k0 + T_kick + 50
  sw_shot = s_shot + int(math.ceil(X_ps["receiver_launch_frame"])) + 1
  sw_keep = s_keep + int(math.ceil(X_sb["receiver_launch_frame"])) + 1
  sw_carv = s_carv + int(math.ceil(launch_c)) + 1
  KS = np.load(C / "keeper" / "states_all.npz")
  save_frame = int(round(float(KS["t_strike"]) / dt))
  CS = np.load(C / "carvajal" / "states_all.npz")
  carv_strike = int(round(float(CS["t_strike"]) / dt))
  S_pass, S_shot = np.load(a.pass_dir / "states_all.npz"), np.load(a.shot_dir / "states_all.npz")
  # Buffon stands in goal for the kick (from Carvajal's strike): his set pose on the kicker's goal
  gb_d = np.asarray(KS["goal_dir"], float)
  gk, ck = np.asarray(K["goal_dir"], float), np.asarray(K["goal_center_m"], float)
  Rg = yaw_R(math.atan2(gk[1], gk[0]) - math.atan2(gb_d[1], gb_d[0]))
  tg = ck - Rg @ np.asarray(KS["goal_center_m"], float)
  tg[2] = 0.0
  swap = s_carv + carv_strike - 30  # on the cut from the live wide take to the close-up of Carvajal's cross
  face = int(round(a.keeper_face_s / dt))

  def actor(name, d, X, start, role=None, **kw):
    return {"name": name, "dir": str(d), "R": np.asarray(X[0]).tolist(), "t": np.asarray(X[1]).tolist(),
            "start": int(start), "role": role, **kw}

  actors = [
    actor("ronaldo_pass", C / "pass_env" / "blender", T_pk, s_pass, "passer", ball=[1, sw_shot - 1],
          visible=[1, k0], strike_frame=int(round(float(S_pass["t_strike"]) / dt))),
    actor("vazquez", C / "shot_env" / "blender", T_sk, s_shot, "shooter", ball=[sw_shot, sw_keep - 1],
          strike_frame=int(round(float(S_shot["t_strike"]) / dt))),
    actor("buffon", C / "keeper_env" / "blender", T_bk, s_keep, "keeper", ball=[sw_keep, sw_carv - 1],
          visible=[1, swap], save_frame=save_frame, material={"silver": "black"}),
    actor("buffon_set", C / "keeper_env" / "blender", (Rg, tg), 0, None, ball=None, frames=[face, face],
          visible=[swap + 1, end], material={"silver": "black"}),
    actor("carvajal", C / "carvajal_env" / "blender", T_ck, s_carv, "crosser", ball=[sw_carv, k0],
          strike_frame=carv_strike),
  ]
  if a.zidane:
    Z = np.load(a.zidane / "states.npz")
    qz = Z["qpos"][0]
    w, x, y, z = qz[3:7]
    fz = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    lat = np.array([-gk[1], gk[0], 0.0])
    px, py = a.zidane_pitch
    spot = ck + px * np.array([gk[0], gk[1], 0.0]) + py * lat
    toward = lat if py < 0 else -lat
    Rz = yaw_R(math.atan2(toward[1], toward[0]) - fz)
    root0 = np.array([qz[0], qz[1], 0.0]) - np.asarray(Z["env_origin"], float) * np.array([1, 1, 0])
    tz = spot - Rz @ root0
    ball = K["qpos"][:, 36:39] - K["env_origin"]
    past = (ball[:, :2] - ck[:2]) @ gk[:2]
    t_str = int(round(float(K["t_contact"]) / dt))
    over = np.nonzero(past > 0.11)[0]
    goal_f = int(over[over > t_str][0]) if len(over[over > t_str]) else t_str + 50
    actors.append(actor("zidane", a.zidane / "blender", (Rz, tz), k0 + goal_f - int(1.0 / dt), "zidane", ball=None))

  out = {"kicker_k0": int(k0), "kicker_dir": str(kd / "blender"), "continuous": True, "actors": actors,
         "chain": {**c, "handoff_gaps_m": gaps, "buffon_goal_offset_m": d_pos, "buffon_goal_offset_deg": d_ang}}
  a.out.write_text(json.dumps(out, indent=1))
  print(f"[assemble] chosen kick env {c['kick_env']}: pass@1, shot@{s_shot + 1}, keeper@{s_keep + 1} "
        f"(save {s_keep + save_frame + 1}), Carvajal@{s_carv + 1} (strike {s_carv + carv_strike + 1}), kicker@{k0 + 1}; "
        f"ball gaps {np.round(gaps, 3).tolist()} m; Buffon's goal {d_pos:.2f} m / {d_ang:.1f} deg off -> {a.out}")


if __name__ == "__main__":
  main()
