"""Place the ball's previous robot (sender) in the frame of the robot that receives it.

A recorded ball (tools/eval_cross.py crosses.npz: state 0.1 s after the sender's strike) is replayed
into the receiver's task rotated and shifted onto the receiver's strike point (eval_render_local /
eval_cross --cross-file). The same rigid map, applied to the sender's whole rollout, puts both robots
in one scene with one continuous ball path:

  R  yaw rotation, R @ v_sender(record) == v_receiver(launch)
  t  translation, R @ p_sender(record) + t == p_receiver(launch)        (env-local positions)
  k0 receiver frame 0 happens at sender frame k0 (sender frame k_rec == receiver frame k_launch)

  python tools/handoff_xform.py --sender outputs/eval/<pass> --sender-env <crosser env> \
      --receiver outputs/eval/<shot>/states_all.npz --receiver-env <i> --out <xform.json>

--sender: eval_cross --dump-states dir (states_all.npz + crosses.npz). --receiver: a states.npz of
eval_render_local --dump-states (one env) or a states_all.npz of eval_cross --dump-states (+ env).
Ball = qpos[36:39] (robot 7 + 29 first, then the ball; the kick task's goal frame comes after it).
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--sender", type=Path, required=True)
  ap.add_argument("--sender-env", type=int, required=True, help="env index in the sender's rollout")
  ap.add_argument("--receiver", type=Path, required=True)
  ap.add_argument("--receiver-env", type=int, default=None, help="env index (receiver = states_all.npz)")
  ap.add_argument("--out", type=Path, required=True)
  a = ap.parse_args()

  S = np.load(a.sender / "states_all.npz")
  C = np.load(a.sender / "crosses.npz")
  dt = float(S["dt"])
  e = a.sender_env
  if e not in set(C["env_ids"].tolist()):
    raise SystemExit(f"sender env {e} delivered no ball (recorded envs: {C['env_ids'][:20]}...)")
  q = S["qpos"][:, e]  # [T, nq]
  ball = q[:, 36:39] - S["env_origins"][e]
  row = int(np.nonzero(C["env_ids"] == e)[0][0])
  p_s = C["pos_rel"][row] + S["target_m"]  # the recorded state itself (env-local)
  v_s = C["vel"][row]
  k_rec = int(np.argmin(np.linalg.norm(ball - p_s, axis=1)))  # its frame in the sender's rollout

  Rv = np.load(a.receiver)
  i = a.receiver_env
  pick = (lambda k: Rv[k][i]) if i is not None else (lambda k: Rv[k])
  p_r = np.asarray(pick("launch_pos"), float)  # env-local in both dumps
  v_r = np.asarray(pick("launch_vel"), float)
  k_launch = float(pick("launch_time")) / float(Rv["dt"])

  yaw = np.arctan2(v_r[1], v_r[0]) - np.arctan2(v_s[1], v_s[0])
  c, s = np.cos(yaw), np.sin(yaw)
  R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  t = p_r - R @ p_s
  # the receiver's ball, mapped back, must continue the sender's: pick the frame offset that matches
  # (k_rec - k_launch is ~1 frame early: the reset writes the ball one step ahead of the dump)
  qr = np.asarray(pick("qpos") if i is None else Rv["qpos"][:, i], float)
  org = np.asarray(Rv["env_origin"] if i is None else Rv["env_origins"][i], float)
  ball_r = qr[:, 36:39] - org
  est = int(round(k_rec - k_launch))

  f0 = max(0, int(np.ceil(k_launch)) + 1)  # receiver frames before its launch: ball parked out of play

  def gap(k0):
    f = np.arange(f0, f0 + 8)
    f = f[(f < len(ball_r)) & (k0 + f >= 0) & (k0 + f < len(ball))]
    return float(np.mean(np.linalg.norm(ball[k0 + f] @ R.T + t - ball_r[f], axis=1))) if len(f) else np.inf

  k0 = min(range(est - 2, est + 3), key=gap)
  err_v = float(np.linalg.norm(R @ v_s - v_r))
  out = {"R": R.tolist(), "t": t.tolist(), "k0": k0, "sender_env": e, "receiver_env": i, "row": row,
         "sender_record_frame": k_rec, "receiver_launch_frame": k_launch,
         "sender_strike_frame": int(round(float(S["t_strike"]) / dt)), "velocity_mismatch_mps": err_v, "ball_gap_m": gap(k0)}
  a.out.write_text(json.dumps(out, indent=1))
  print(f"[handoff] yaw {np.degrees(yaw):.1f} deg, t {np.round(t, 2)}, receiver starts at sender frame {k0}; "
        f"|R v_s - v_r| = {err_v:.3f} m/s, ball gap at the switch {gap(k0):.3f} m (both should be ~0)")


if __name__ == "__main__":
  main()
