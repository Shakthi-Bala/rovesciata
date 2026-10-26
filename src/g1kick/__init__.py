"""Registers the Stage 3 kick-with-ball task with mjlab. Import before mjlab's train/play."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .buildup import g1_first_time_shot_env_cfg, g1_keeper_save_env_cfg, g1_receive_cross_env_cfg
from .cross import g1_cross_ball_env_cfg
from .env_cfg import g1_kick_ball_env_cfg

TASK_ID = "G1-Kick-Ball-Flat"
LANDING_TASK_ID = "G1-Kick-Ball-Landing-Flat"  # + fall penalty, for kick -> landing -> get-up
GETUP_TASK_ID = "G1-Kick-Ball-Getup-Flat"  # + fall penalty + 50% of resets in the get-up phase
GUARD_TASK_ID = "G1-Kick-Ball-Guard-Flat"  # + fall penalty + hip joint guard (no leg twisting)
GETUP_RELAX_TASK_ID = "G1-Kick-Ball-Guard-Relax-Flat"  # + tracking terminations loosened after touchdown
TOUCHDOWN_S = 1.33  # kick_with_landing_75fps: touchdown at frame 100


def _rl_cfg():
  cfg = unitree_g1_tracking_ppo_runner_cfg()
  cfg.experiment_name = "g1_kick_ball"
  return cfg


register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(),
  play_env_cfg=g1_kick_ball_env_cfg(play=True),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id=LANDING_TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(fall_penalty=200.0),
  play_env_cfg=g1_kick_ball_env_cfg(play=True, fall_penalty=200.0),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id=GETUP_TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(fall_penalty=200.0, getup_bias_prob=0.5),
  play_env_cfg=g1_kick_ball_env_cfg(play=True, fall_penalty=200.0),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id=GUARD_TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(fall_penalty=200.0, joint_guard=True),
  play_env_cfg=g1_kick_ball_env_cfg(play=True, fall_penalty=200.0, joint_guard=True),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id=GETUP_RELAX_TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(fall_penalty=200.0, joint_guard=True, relax_after_landing_s=TOUCHDOWN_S),
  play_env_cfg=g1_kick_ball_env_cfg(play=True, fall_penalty=200.0, joint_guard=True,
                                    relax_after_landing_s=TOUCHDOWN_S),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

CROSS_TASK_ID = "G1-Cross-Ball-Flat"  # Carvajal: deliver the cross onto the bicycle-kick strike point

register_mjlab_task(
  task_id=CROSS_TASK_ID,
  env_cfg=g1_cross_ball_env_cfg(),
  play_env_cfg=g1_cross_ball_env_cfg(play=True),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

CARVAJAL_TASK_ID = "G1-Kick-Ball-Carvajal-Flat"  # Relax task, 80 % of crosses delivered by the crosser policy
_CARVAJAL = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data/crosses/carvajal_cross5.npz")

register_mjlab_task(
  task_id=CARVAJAL_TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(fall_penalty=200.0, joint_guard=True, relax_after_landing_s=TOUCHDOWN_S,
                               cross_file=_CARVAJAL),
  play_env_cfg=g1_kick_ball_env_cfg(play=True, fall_penalty=200.0, joint_guard=True,
                                    relax_after_landing_s=TOUCHDOWN_S, cross_file=_CARVAJAL),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# Linked: the kicker starts at its own spot and bends its run-up onto the path of a cross actually
# delivered by the crosser policy (cross5, 1k recorded crosses), reacting once the ball is in the air.
LINKED_TASK_ID = "G1-Kick-Ball-Carvajal-Linked-Flat"
_CARVAJAL_1K = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data/crosses/carvajal_cross5_1k.npz")

register_mjlab_task(
  task_id=LINKED_TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(fall_penalty=200.0, joint_guard=True, relax_after_landing_s=TOUCHDOWN_S,
                               cross_file=_CARVAJAL_1K, cross_file_prob=0.9, adaptive_runup=True),
  play_env_cfg=g1_kick_ball_env_cfg(play=True, fall_penalty=200.0, joint_guard=True, relax_after_landing_s=TOUCHDOWN_S,
                                    cross_file=_CARVAJAL_1K, cross_file_prob=1.0, adaptive_runup=True),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# Carvajal's real cross is a cut-back: inside of the right foot, back across his run to his left.
# Monocular reconstruction turned the swing forward-right, so deliver 80 deg left of the swing.
CROSS_CUTBACK_TASK_ID = "G1-Cross-Ball-Cutback-Flat"

register_mjlab_task(
  task_id=CROSS_CUTBACK_TASK_ID,
  env_cfg=g1_cross_ball_env_cfg(target_az_deg=80.0),
  play_env_cfg=g1_cross_ball_env_cfg(play=True, target_az_deg=80.0),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# --- the build-up (docs/full_sequence.md) ---------------------------------------------------
# Ronaldo's cut-back: a lofted ball to Vazquez's strike point, 14 m, landing at his foot after 1.4 s
PASS_TASK_ID = "G1-Pass-Ball-Flat"
_PASS = dict(cross_dist_m=14.0, target_height=0.11, flight_time_s=1.4)
register_mjlab_task(
  task_id=PASS_TASK_ID,
  env_cfg=g1_cross_ball_env_cfg(relax_after_s=1.85, **_PASS),
  play_env_cfg=g1_cross_ball_env_cfg(play=True, relax_after_s=1.85, **_PASS),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# Vazquez: Ronaldo's cut-back in from his front-left, struck first time toward the goal
SHOT_TASK_ID = "G1-Shot-FirstTime-Flat"
register_mjlab_task(
  task_id=SHOT_TASK_ID,
  env_cfg=g1_first_time_shot_env_cfg(relax_after_s=2.6),  # vazquez_shot_30fps: strike 2.73 s
  play_env_cfg=g1_first_time_shot_env_cfg(play=True, relax_after_s=2.6),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# shot1 plateaued at ~20 % strikes on scripted lobs: train on Ronaldo's recorded passes (80 %), with
# stronger/wider strike shaping
SHOT_PASSES_TASK_ID = "G1-Shot-FirstTime-Passes-Flat"
_PASSES = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data/crosses/ronaldo_pass1.npz")
_SHOT2 = dict(relax_after_s=2.6, strike=(8.0, 10.0, 0.3, 0.25), cross_file=_PASSES, cross_file_prob=0.8)
register_mjlab_task(
  task_id=SHOT_PASSES_TASK_ID,
  env_cfg=g1_first_time_shot_env_cfg(**_SHOT2),
  play_env_cfg=g1_first_time_shot_env_cfg(play=True, **_SHOT2),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# Buffon: dive and push the shot away (save/face times from his reference, set at registration)
KEEPER_TASK_ID = "G1-Keeper-Save-Flat"
# buffon_save_30fps: set 2.3 s, take-off 2.6 s, hands meet the ball 2.9 s, lands 3.2 s
_BUFFON = dict(save_time_s=2.9, face_time_s=2.3, dive_from_s=2.5)
register_mjlab_task(
  task_id=KEEPER_TASK_ID,
  env_cfg=g1_keeper_save_env_cfg(**_BUFFON),
  play_env_cfg=g1_keeper_save_env_cfg(play=True, **_BUFFON),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# keeper1c: 31 % saves but episodes end at the take-off (ee_body_pos terminations; adaptive sampling
# 79 % on the dive bin): a G1 cannot follow Buffon's flying dive closely -> loosen 6x from 2.4 s
KEEPER_LOOSE_TASK_ID = "G1-Keeper-Save-Loose-Flat"
# keeper2 (loose) still failed from the motion start: it sank out of the opening stand within 0.6 s
# (adaptive sampling had put ~80 % of starts on the dive) -> half of the starts uniform over the motion
_BUFFON_LOOSE = dict(_BUFFON, dive_from_s=2.4, relax_scale=6.0, adaptive_uniform_ratio=0.5)
register_mjlab_task(
  task_id=KEEPER_LOOSE_TASK_ID,
  env_cfg=g1_keeper_save_env_cfg(**_BUFFON_LOOSE),
  play_env_cfg=g1_keeper_save_env_cfg(play=True, **_BUFFON_LOOSE),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# keeper1c-3 never stood through the opening (episodes ~25 steps from any start); the shot2 policy
# stands fine in this env with Buffon's motion, so the keeper policies had learned to throw themselves
# at the save: no fall penalty (pass/shot use -200). Loose dive + uniform starts + fall penalty.
KEEPER_FALL_TASK_ID = "G1-Keeper-Save-Loose-Fall-Flat"
_BUFFON_FALL = dict(_BUFFON_LOOSE, fall_penalty=200.0)
register_mjlab_task(
  task_id=KEEPER_FALL_TASK_ID,
  env_cfg=g1_keeper_save_env_cfg(**_BUFFON_FALL),
  play_env_cfg=g1_keeper_save_env_cfg(play=True, **_BUFFON_FALL),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# The save must reach Carvajal (the real move: save -> ball worked out to Carvajal -> cross -> kick).
# Carvajal strikes 16.8 m out, 10.3 m to the side of the goal centre in the full-move scene, 18 m from
# the save: parry toward there at ~9 m/s (rolls ~18 m in ~3 s on this grass).
KEEPER_PARRY_TASK_ID = "G1-Keeper-Parry-Flat"
CARVAJAL_SPOT_PITCH = (-16.82, 10.34)
_SHOTS = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data/crosses/vazquez_shot2.npz")
_BUFFON_PARRY = dict(_BUFFON_FALL, parry_target_pitch=CARVAJAL_SPOT_PITCH, parry=(15.0, 9.0),
                     cross_file=_SHOTS, cross_file_prob=0.8)  # 224 shots from shot2 on Ronaldo's passes
register_mjlab_task(
  task_id=KEEPER_PARRY_TASK_ID,
  env_cfg=g1_keeper_save_env_cfg(**_BUFFON_PARRY),
  play_env_cfg=g1_keeper_save_env_cfg(play=True, **_BUFFON_PARRY),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# Carvajal crosses the ball rolling out from Buffon's save (recorded parries), cut-back like cross10
RECEIVE_CROSS_TASK_ID = "G1-Cross-Receive-Flat"
_PARRIES = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data/crosses/buffon_parries.npz")
register_mjlab_task(
  task_id=RECEIVE_CROSS_TASK_ID,
  env_cfg=g1_receive_cross_env_cfg(parry_file=_PARRIES, target_az_deg=80.0),
  play_env_cfg=g1_receive_cross_env_cfg(play=True, parry_file=_PARRIES, target_az_deg=80.0),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# The kick task always crossed from Ronaldo's front-RIGHT (60 deg). In the match the cross came from
# Carvajal on the attacking right wing, i.e. from Ronaldo's front-LEFT (his back to goal), which made
# the whole simulated move a mirror image of the real one (Carvajal on the wrong wing).
CARVAJAL_LEFT_TASK_ID = "G1-Kick-Ball-Carvajal-Left-Flat"
_KICK_LEFT = dict(fall_penalty=200.0, joint_guard=True, relax_after_landing_s=TOUCHDOWN_S, cross_file=_CARVAJAL,
                  cross_from_deg=-60.0)
register_mjlab_task(
  task_id=CARVAJAL_LEFT_TASK_ID,
  env_cfg=g1_kick_ball_env_cfg(**_KICK_LEFT),
  play_env_cfg=g1_kick_ball_env_cfg(play=True, **_KICK_LEFT),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# --- after the mirror fix (front-left crosses, ball22): Carvajal on the attacking RIGHT wing ----------
# tools/carvajal_spot.py on ball22's kicks of Carvajal's crosses: strike 17.05 m out, 10.2 m to the
# attacker's right; a parry from Buffon's save point travels 17.7 m and arrives from -23.4 deg of his TORSO
# heading (the task's reference; +25.3 was measured from the pelvis, turned 49 deg from the torso at the strike)
CARVAJAL_SPOT_PITCH_R = (-17.05, -10.2)
KEEPER_PARRY_R_TASK_ID = "G1-Keeper-Parry-R-Flat"
_BUFFON_PARRY_R = dict(_BUFFON_PARRY, parry_target_pitch=CARVAJAL_SPOT_PITCH_R)
register_mjlab_task(
  task_id=KEEPER_PARRY_R_TASK_ID,
  env_cfg=g1_keeper_save_env_cfg(**_BUFFON_PARRY_R),
  play_env_cfg=g1_keeper_save_env_cfg(play=True, **_BUFFON_PARRY_R),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
RECEIVE_CROSS_R_TASK_ID = "G1-Cross-Receive-R-Flat"
_PARRIES_R = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data/crosses/buffon_parries_r.npz")
register_mjlab_task(
  task_id=RECEIVE_CROSS_R_TASK_ID,
  env_cfg=g1_receive_cross_env_cfg(parry_file=_PARRIES_R, arrive_from_deg=-23.4, target_az_deg=80.0),
  play_env_cfg=g1_receive_cross_env_cfg(play=True, parry_file=_PARRIES_R, arrive_from_deg=-23.4, target_az_deg=80.0),
  rl_cfg=_rl_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
