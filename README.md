# Ronaldo's Bicycle Kick on a Unitree G1 Humanoid

**From one broadcast replay to a physics-simulated humanoid that strikes the ball overhead: the kick is learned from video alone, with no motion capture.**

<p>
  <img alt="MuJoCo Warp" src="https://img.shields.io/badge/sim-MuJoCo%20Warp-1f6feb">
  <img alt="PyTorch PPO" src="https://img.shields.io/badge/RL-PPO%20(rsl__rl)-ee4c2c">
  <img alt="GVHMR" src="https://img.shields.io/badge/vision-GVHMR%20%2B%20YOLOv8-6f42c1">
  <img alt="Blender Cycles" src="https://img.shields.io/badge/render-Blender%20Cycles-f5792a">
  <img alt="Unitree G1" src="https://img.shields.io/badge/robot-Unitree%20G1%2029--DoF-2ea44f">
</p>

Cristiano Ronaldo's overhead kick vs Juventus (UEFA Champions League quarter-final, 3 April 2018)
reconstructed in 3D from a single TV camera, retargeted to a 29-DoF Unitree G1, and learned as a
physics-based control policy with deep reinforcement learning, including the cross and the strike.
Then the whole move: five simulated players, one ball, from Ronaldo's cut-back to the goal
([▶ 1080p video](docs/media/full_move_1080p.mp4), and at the [end of this page](#the-whole-move-live)).

<p align="center">
  <img src="docs/media/hero.gif" alt="Broadcast replay, GVHMR 3D body reconstruction, kinematic G1 retarget, and the trained G1 policy striking a crossed ball in physics simulation, synchronised" width="100%">
</p>
<p align="center"><sub>Left to right: broadcast replay · 3D human reconstruction (GVHMR) · motion retargeted to the G1 · trained RL policy in MuJoCo physics (real 0.8 s jump) meeting a crossed ball overhead (green ghost = reference). Shown at the replay's 3× slow motion.</sub></p>

<p align="center">
  <img src="docs/media/stadium_replay.gif" alt="Path-traced slow-motion replay in a floodlit stadium: the G1 jumps and strikes the crossed ball overhead in front of a packed stand" width="100%">
</p>
<p align="center"><sub>The same policy, path-traced in Blender Cycles in a procedural night-match stadium. Every robot pose and the ball come straight from the MuJoCo simulation; nothing is animated by hand. <b><a href="docs/media/full_move_1080p.mp4">▶ The whole move in 1080p (56 s)</a></b> · <a href="docs/media/goal_and_celebration.mp4">the goal and celebration (30 s)</a>.</sub></p>

## At a glance

- **What:** a full football move, the build-up to Ronaldo's 2018 bicycle kick against Juventus,
  learned by simulated Unitree G1 humanoids **from broadcast video** (motion capture only for the
  get-up after the landing), and rendered as a TV broadcast from UEFA's own camera positions.
- **How:** monocular 3D human reconstruction → robot retargeting → GPU-parallel deep RL
  (PPO, 4096 MuJoCo-Warp environments) → five policies chained through the ball they pass.
- **Results:** a real-speed overhead kick learned only through a curriculum (0% → **87.9%**),
  **87.1%** goals into a FIFA goal at 14.7 m/s, and the whole move pass → shot → save → cross → kick
  as one physics chain (**48%** goals).
- **Skills:** deep reinforcement learning and reward design · whole-body humanoid control ·
  computer vision (tracking, 3D pose, camera calibration) · physics simulation · motion retargeting
  and IK · path-traced rendering · HPC/Slurm pipelines · debugging learned behaviour (reward hacks,
  failure diagnosis).

<table>
  <tr>
    <td width="50%"><img src="docs/media/cross_to_goal.gif" alt="Two G1 robots: one crosses, the other meets it with a bicycle kick and scores" width="100%"><br><sub><b>Two policies, one ball.</b> A second G1 plays Carvajal; its simulated cross flies into the bicycle kick.</sub></td>
    <td width="50%"><img src="docs/media/zidane_reaction.gif" alt="Zidane's touchline reaction from TV close-ups next to the G1 policy doing the same" width="100%"><br><sub><b>Zidane on the touchline.</b> Hand on head, then applause: TV close-ups (left) tracked by a G1 policy (right).</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/media/stance.gif" alt="The G1 standing with hands on hips after the celebration run" width="100%"><br><sub><b>The celebration.</b> Gets up, runs along the touchline like Ronaldo, then his hands-on-hips stance.</sub></td>
    <td width="50%"><img src="docs/media/ovation.gif" alt="Thousands of G1 robot spectators standing and clapping" width="100%"><br><sub><b>A standing ovation.</b> ~35k G1 spectators rise for the goal, as the Juventus fans did.</sub></td>
  </tr>
</table>

## Highlights

| | |
|---|---|
| **Real-speed bicycle kick** | **0% → 87.9%** episodes completed at the real 0.8 s airtime, via an airtime curriculum |
| **Strikes a crossed ball overhead** | **88.7%** strike rate at real speed; a dense proximity reward took strikes from 19.5% to 90.6% |
| **Scores goals** | **87.1%** goals into a FIFA-size goal 11 m away at **14.7 m/s** (from 0.8% and 1.7 m/s) |
| **Lands, gets up, celebrates** | One 18 s policy, kick → landing → get-up → Ronaldo's touchline run → hands on hips: **96.5%** without a fall |
| **The whole move, five robots** | Pass (**100%**) → first-time shot (**44%**) → diving save, parried out (**47%**, none conceded) → cross (**96%**) → bicycle kick (**48%** goals), chained through the ball |
| **Broadcast-accurate cameras** | Five UEFA cameras recovered from pitch markings (PnP, 2–26 px reprojection error) |
| **No mocap, one camera** | 3D motion from a moving, zooming TV camera, made physically consistent (slow-motion detection, contact-pinned run-up, ballistic flight) |
| **Scale** | 4096 parallel MuJoCo-Warp environments per GPU, ~127k sim steps/s; ~1–1.5 h per policy |

<p align="center">
  <img src="docs/media/sim_real_speed.gif" alt="Trained G1 policy performing the bicycle kick at real speed in physics simulation" width="60%">
</p>
<p align="center"><sub>Real-speed policy (0.8 s airtime) with the ball: run-up, plant, the kicking leg meets the cross overhead, then a controlled landing on the back. White = simulated robots, green = reference motion.</sub></p>

## How it works

```mermaid
flowchart LR
  A["Broadcast replay<br/>(UEFA, 25 fps)"] --> B["Person tracking<br/>YOLOv8 + ByteTrack"]
  B --> C["3D human motion<br/>GVHMR → SMPL-X"]
  C --> D["Retargeting<br/>GMR → G1 29-DoF"]
  D --> E["Physics-consistent root<br/>contacts + ballistic COM"]
  E --> F["Motion tracking RL<br/>BeyondMimic / PPO in mjlab"]
  F --> G["Airtime curriculum<br/>0.6 → 0.7 → 0.8 s"]
  G --> H["Ball task<br/>cross + strike rewards"]
  H --> I["Goal + landing<br/>aim, power, fall penalty"]
```

1. **Video → 3D human.** Ronaldo is tracked through a crowded penalty box (YOLOv8 + ByteTrack) and
   his full-body motion is reconstructed in 3D with [GVHMR](https://github.com/zju3dv/GVHMR) (SMPL-X).
2. **Human → robot.** [GMR](https://github.com/YanjieZe/GMR) retargets the motion to the G1's
   29 joints; a physics pass rebuilds the root trajectory (below).
3. **Robot → policy.** A [BeyondMimic](https://beyondmimic.github.io/)-style whole-body tracking
   policy is trained with PPO in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp, GPU).
4. **Curriculum.** The real jump is out of reach from scratch, so the reference jump is scaled up
   step by step (0.6 → 0.7 → 0.8 s airtime), warm-starting each stage from the last.
5. **Ball.** A custom mjlab task launches a lofted cross that meets the kicking foot at the strike
   frame and rewards contact, foot–ball proximity, and aimed, powerful shots at a physical goal.
6. **Landing.** The landing comes from a second (close-up) camera angle, stitched onto the kick
   with a pose-matched join; a fall penalty makes the policy learn to land instead of crashing.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/fig_curriculum_dark.png">
  <img src="docs/media/fig_curriculum_light.png" alt="Bar chart: success 0% for the real-speed kick trained from scratch; 79%, 89%, 88% along the airtime curriculum 0.6, 0.7, 0.8 s" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/fig_training_dark.png">
  <img src="docs/media/fig_training_light.png" alt="Training curves: mean episode length stays near 2.5 s from scratch, while the curriculum run reaches about 7.8 s at the real airtime" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/fig_ball_dark.png">
  <img src="docs/media/fig_ball_light.png" alt="Bar charts: strike rate rises from 19.5% to 90.6% and ball speed toward goal from 1.25 to 6.65 m/s when a dense proximity reward is added" width="100%">
</picture>

| Run | Reference airtime | Initialised from | Success | Body error¹ | Ball strikes | Ball → goal |
|---|---|---|---|---|---|---|
| LAFAN1 dance (pipeline check) | – | scratch | 99.6% | 3.3 cm | – | – |
| Kick, real jump | 0.8 s | scratch | 0% | – | – | – |
| Kick, curriculum step 1 | 0.6 s | scratch | 79.3% | 12.9 cm | – | – |
| Kick, curriculum step 2 | 0.7 s | step 1 | 88.7% | 12.9 cm | – | – |
| **Kick, real jump** | **0.8 s** | step 2 | **87.9%** | 13.8 cm | – | – |
| Ball, contact reward | 0.6 s | step 1 + ball inputs | 68.0% | 13.1 cm | 19.5% | 1.25 m/s |
| **Ball, + proximity reward** | 0.6 s | previous | 79.3% | 13.4 cm | **90.6%** | **6.65 m/s** |
| Ball, curriculum step 2 | 0.7 s | previous | 78.1% | 14.1 cm | 90.6% | 5.65 m/s |
| **Ball, real jump** | **0.8 s** | previous | 76.2% | 15.1 cm | **88.7%** | 4.08 m/s |
| Shots: aim + power, bouncy ball | 0.8 s | previous | 69.1% | 15.0 cm | 78.9% | – |
| Kick → land → lie, fall penalty | 0.8 s | previous | 92.6% | 29.3 cm | 96.9% | – |
| **+ hip guard (no leg twist)** | **0.8 s** | previous | **93.4%** | 27.7 cm | **98.8%** | – |
| Kick → land → get up (LAFAN1) | 0.8 s | previous | 91.8% | 10.5 cm | 93.0% | – |
| **+ celebration run, hands on hips (18 s)** | **0.8 s** | previous | **96.5%** | **7.9 cm** | 91.0% | – |
| Zidane's reaction (hand on head → applause, 7.9 s) | – | scratch | 94.5% | 5.0 cm | – | – |
| **+ relaxed standing pose** | – | previous | **100%** | **3.5 cm** | – | – |

<sub>256 evaluation episodes of 10 s each (~8 kick cycles; ~4 for the kick → land → lie motion). Success = no early termination.
¹ Root-relative mean per-body position error. Ball strikes = episodes with a kicking-foot/ball
contact inside the strike window. Ball → goal = mean of the max ball speed toward the goal.</sub>

### Scoring goals

<p align="center">
  <img src="docs/media/goal.gif" alt="Side view: the G1 performs the bicycle kick, the ball travels across the pitch and into the goal 11 m away" width="85%">
</p>
<p align="center"><sub>One real-speed kick, side view: overhead strike, the ball travels 11 m into a physical goal frame (rendered without the reference ghost).</sub></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/fig_goals_dark.png">
  <img src="docs/media/fig_goals_light.png" alt="Bar charts over four training stages: goals rise from 0.8% to 42%, 70% and 87%, shots on target from 10% to 90%, and shot speed from 1.7 to 14.7 m/s" width="100%">
</picture>

A FIFA-size goal (7.32 × 2.44 m) stands 11 m behind the strike point, roughly where it was in
Turin. During training, a ballistic + bounce prediction of where the ball will cross the goal line
drives two rewards: **on target** (Gaussian in the miss distance to the goal mouth) and **power ×
on target** (speed toward goal up to 20 m/s, counted only for aimed shots). The goal is a physical
frame and net that collide with the ball only. Goals are then measured in simulation: one kick per
episode, the reference held at its last frame, and the ball left to fly for 5 s; a goal counts only if
the simulated ball crosses the line between the posts and under the bar.

| Single kick, 256 episodes | Strikes | On target | Goals | Goals given a strike | Shot speed |
|---|---|---|---|---|---|
| ① Speed-toward-goal reward | 90.6% | 10.2% | 0.8% | 0.9% | 1.66 m/s |
| ② + on-target and power rewards | 85.2% | 67.6% | 41.8% | 49.1% | 3.33 m/s |
| ③ + bouncy ball, 20 m/s target, fall penalty | 82.8% | 74.6% | 70.3% | 84.9% | 10.77 m/s |
| **④ + hip guard, land-and-lie** | **97.3%** | **89.8%** | **87.1%** | **89.6%** | **14.65 m/s** |

## The whole move

The UEFA "all angles" video shows the whole goal: the live wide shot has the real-time build-up, and
replays from a pitch-side camera and from behind the goal show Ronaldo's cut-back, Vázquez's shot
and Buffon's save at real speed. Each player was reconstructed (GVHMR → GMR) and trained as its own
policy on a ball the previous player actually played:

| Player | Task | Trained on | Result (512 envs) |
|---|---|---|---|
| Ronaldo | cut-back pass, lofted 14 m to Vázquez | scripted target | **100%** delivered, 1.40 s flight, median 0.84 m off, 12.3 m/s |
| Vázquez | first-time shot of the incoming pass | Ronaldo's recorded passes | **44%** struck, 11.9 m/s |
| Buffon | recovery run, dive, save parried out toward Carvajal | Vázquez's recorded shots | **47%** saved, **0** conceded; parries roll to Carvajal (median 2 m off) |
| Carvajal | cut-back cross of the ball rolling out from the save | Buffon's recorded parries (position, velocity, spin) | **96%** struck, median 1.07 m from Ronaldo's strike point |
| Ronaldo | the bicycle kick | Carvajal's recorded crosses | **48%** goals (72% of strikes) |

The scene is assembled from the hand-offs: a recorded ball is replayed into the next robot's task
rotated and shifted onto its strike point, so the same rigid map places that robot's whole rollout
in the previous one's frame ([`tools/handoff_xform.py`](tools/handoff_xform.py),
[`tools/assemble_full_chain.py`](tools/assemble_full_chain.py)). Composed down to Ronaldo's kick,
every switch of the ball between two simulations is within 11 cm, and Buffon's own goal lands
1.9 m / 1.3° from the goal the ball goes into. Two things are not simulated: during the kick Buffon
is one held pose of his set position, and the crowd's clapping is keyframed.

**Cameras.** Broadcast cameras stand still and pan/tilt/zoom, so one frame per angle fixes each:
FIFA pitch landmarks (posts, crossbar, box corners, penalty spot, arc) marked in the UEFA frame give
the camera position, orientation and zoom by PnP over a focal-length search
([`tools/calibrate_shot.py`](tools/calibrate_shot.py), [`data/cameras/`](data/cameras)): the main
camera sits on the halfway line, 34 m behind the near touchline and 15.8 m up, at 129 mm. The edit
follows the all-angles video: live take, close-ups of Carvajal's cross and the kick, replays from
behind the goal, the high near and far side, the reverse long zoom and the net, the fans, Zidane.

## Engineering challenges solved

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/fig_physics_root_dark.png">
  <img src="docs/media/fig_physics_root_light.png" alt="Pelvis height over time: the monocular estimate drifts from 1.35 m to 0.4 m; the physics-consistent root keeps the run-up on the ground and follows a gravity arc after takeoff" width="100%">
</picture>

### Reconstructing motion from broadcast video

- **The replay is in slow motion.** Timing the same moments on the live broadcast (takeoff →
  ball contact 0.32 s, airtime ≈ 0.8 s) showed the replay is ~3× slow motion, so the motion is
  treated as 75 fps. At face value (25 fps) the robot would need 1.8 s of hang time.
- **Monocular height drift.** The broadcast camera moves and zooms (likely a cable cam), so GVHMR's
  visual odometry fails and a rotation-only bundle adjustment ([`tools/broadcast_vo.py`](tools/broadcast_vo.py))
  doesn't fit either. The reconstruction is run camera-static and the root is rebuilt from physics:
  the lowest point on the ground through the run-up, and the centre of mass on a ballistic arc
  (gravity + measured airtime) in flight. Joint angles are untouched.
### Learning and reward design

- **An unreachable jump.** The real kick needs a 0.51 m centre-of-mass jump at 3.15 m/s takeoff.
  Trained directly, the policy plateaus at 2.5 s episodes; an airtime curriculum with warm starts
  reaches 87.9% success.
- **Sparse contact reward.** Rewarding only an exact foot–ball touch left the policy in near
  misses (19.5%). A dense Gaussian foot–ball proximity term around the strike raised it to 90.6%.
- **A dead ball.** MuJoCo's default soft contact gave the ball a restitution of 0.14, which capped
  shot speed near 3 m/s however hard the robot kicked. Direct stiffness/damping on the ball's contacts
  (with contact priority so they apply to every pair) gives a realistic bounce (e ≈ 0.75).
- **A reward hack that bent the knee backwards.** Chasing the shot rewards, the policy twisted the
  kicking thigh with hip yaw (up to 2.7 rad vs ≤ 0.4 rad in the reference) so the shin met the ball
  from an unnatural angle: the knee looked inverted. A dead-banded penalty plus early termination
  on hip yaw/roll deviation removed the twist (max 0.81 rad), and goals *rose* from 68% to 87%.
### Extending the performance: landing, get-up, celebration, more players

- **Landing from a second camera.** The side replay cuts off after the strike, so the landing comes
  from the close-up angle (real time, 25 fps), joined at the best-matching pose with a 0.2 s blend
  and a Procrustes yaw alignment, then re-grounded with the robot's own collision geometry. Warm-started
  kick policies ignored the landing until falling cost them (a −200 termination penalty).
- **Getting back up.** Ronaldo springs up with one hand in under a second; tracking that from
  the landing gave 0% success in two attempts. The get-up is a supine roll-and-stand from LAFAN1
  (motion capture, already retargeted to the G1) stitched after the landing, and the tracking
  terminations are loosened at touchdown (×3, tightening back by the end) so the policy practises
  standing up from its *own* landing pose: 0% → 91.8%.
- **A celebration filmed by panning cameras.** The broadcast cameras follow Ronaldo, so in the
  reconstruction he runs on the spot. The root is rebuilt from planted feet (a stance foot does not
  slide), giving a 2.3 m/s jog, then the clips are chained with eased starts and blended joins
  ([`tools/stitch_celebration.py`](tools/stitch_celebration.py)).
- **Nowhere to stop.** The run ended mid-stride, and a body cannot freeze mid-stride: the robot fell
  at the very end. The run now slows down and blends into Ronaldo's stance, hands on hips, solved
  with arm IK ([`tools/make_hands_on_hips.py`](tools/make_hands_on_hips.py)) and held for 3 s.
- **Carvajal's cross from a 0.6 s clip.** The replay starts mid-dribble at 3 m/s, so the crosser's
  reference is stand → jog in → his dribble and cross → stop, with ground speed blended across joins.
  The ball only appears 0.1 s before the strike (resting on the strike spot, the jogging feet knocked
  it away), and power + delivery rewards turned taps (3.9 m/s) into crosses (10 m/s). A single
  camera seen from behind also mirrored his swing: the real cut-back goes across his body to his
  left, so the delivery target sits 80° left of the reconstructed swing. Crosses are handed to the
  kicker as recorded ball states, rotated and timed onto its strike point; the two rollouts share
  one scene in the render ([`tools/eval_cross.py`](tools/eval_cross.py), `blender_render.py --partner`).
- **Zidane from the waist up.** The touchline shots are close-ups: GVHMR invents legs it can't see
  (the root floated to 1.3 m), the G1's arms are shorter than a human's, and the contacts are
  under-reconstructed (a hand *on* his head stayed 0.19 m away; the claps never closed). The legs and
  pelvis come from a standing frame instead, and arm IK ([`tools/upper_body_ik.py`](tools/upper_body_ik.py))
  places each palm relative to the shoulder in the torso frame, scaled to the G1's arm length;
  contacts are detected relative to each clip's closest approach and pinned onto the G1's head and
  the other palm. The two gestures are chained with a relaxed stand before and after.
### Chaining five robots through one ball

- **A mirrored move.** The kick task always crossed from Ronaldo's front-right; in Turin the cross came
  from Carvajal on the attacking right wing, i.e. from Ronaldo's front-left (his back to goal). Every
  robot placed from the hand-offs inherited it: Carvajal crossed from the wrong wing and UEFA's camera
  positions could not match. The kick was retrained on front-left crosses (goals 37.5% → 40.6% on the
  same recorded crosses), and the keeper and Carvajal were retrained for the real geometry.
- **A keeper that threw himself at the save.** Three keeper runs never stood through the opening
  stand: with large save rewards and no fall penalty (a dive looks like a fall), the policy dove at
  everything. Swapping policies showed the environment was fine (the shot policy stood still in it).
  A −200 fall penalty, with the tracking terminations loosened 6× from the take-off so the dive stays
  allowed, fixed it: from 0% to standing, running back and saving in every evaluation.
- **A rolling ball depends on its spin.** Buffon's parry rolls ~18 m to Carvajal over the grass
  (0.8 m/s² rolling friction, ~15% speed lost per bounce). Carvajal's task replays the recorded
  roll (position, velocity *and* angular velocity), so the simulation reproduces it exactly instead
  of a ballistic guess.
- **Hips vs shoulders.** The first full chain had clean hand-offs but put Buffon's goal 14.6 m and 50°
  from the real one: the parry's arrival angle was measured from Carvajal's pelvis, while his task
  measures it from his torso, which is turned 49° from his hips at the moment he crosses.
- **Robots switching on camera.** In wide shots, Buffon changing from his dive rollout to his standing
  pose, or the kicking Ronaldo appearing at his run-up, showed as pop-ins. The switches now happen on
  cuts to close-ups of Carvajal's cross and of the kick.
### Infrastructure

- **Warm-starting with new inputs.** Ball observations are appended to the policy input; the
  first layer, normaliser and Adam moments are widened with zeros ([`tools/expand_checkpoint.py`](tools/expand_checkpoint.py)),
  so the kick policy keeps its behaviour while learning to use the ball.
- **Headless cluster rendering.** GPU nodes lack an EGL loader. MuJoCo renders through OSMesa,
  with a careful library load order (torch/Triton's LLVM vs Mesa's LLVM, libstdc++ versions);
  see [`tools/gl_run.py`](tools/gl_run.py).

## Repository layout

```
src/g1kick/            mjlab tasks "G1-Kick-Ball-*": ball, physical goal, cross-launching motion command,
                       kick/shot rewards, fall penalty, hip guard; cross.py (Carvajal), buildup.py
                       (pass, first-time shot, keeper save/parry, crossing a rolling ball)
tools/
  select_track.py      YOLO+ByteTrack detection, pick one player's track -> GVHMR boxes
  gvhmr_demo.py        GVHMR runner (SMPL-X-only rendering fallback)
  broadcast_vo.py      rotating/zooming-camera bundle adjustment (rotation-only VO)
  retarget_gvhmr.py    GMR retarget at the true frame rate + physics-consistent root
  stitch_landing.py    join the close-up landing onto the side-view kick (pose-matched, blended)
  reground_mjlab.py    re-pin the landing to the floor with the mjlab G1 collision model
  make_land_and_lie.py kick -> land -> settle -> lie reference
  stitch_celebration.py chain clips (eased starts, blended joins, root from planted feet)
  upper_body_ik.py     waist-up gestures -> G1 arms with contact-aware IK (Zidane)
  record_parries.py    Buffon's saves followed until they roll out to Carvajal (with spin)
  handoff_xform.py     place a robot in the frame of the robot it passes to (ball hand-off)
  assemble_full_chain.py  the whole move as one scene: pass -> shot -> save -> cross -> kick
  calibrate_shot.py    UEFA camera position/zoom from pitch markings (PnP)
  make_crowd_poses.py  G1 spectator poses (seated, standing, clapping, hands on head)
  eval_cross.py        evaluate the crosser and record its crosses for the kicker
  csv_to_npz_local.py  mjlab motion conversion, local (no WandB)
  expand_checkpoint.py widen a policy's inputs for new observations
  eval_render_local.py headless evaluation metrics + video
  export_blender_scene.py  dumped rollout -> meshes + per-frame geom poses
  blender_stadium.py   procedural floodlit stadium (pitch, stands, crowd, roofs, boards, lights)
  blender_render.py    Cycles broadcast edit of a rollout (live shot + slow-motion replays, haze, bloom)
  make_readme_*.py     the figures and GIFs on this page
slurm/                 cluster jobs: stage1_gvhmr.sbatch (video -> robot motion), detect_tracks.sbatch (YOLO tracks),
                       stage0_track.sbatch (train/eval), eval_render.sbatch (re-render a checkpoint),
                       record_crosses.sbatch / record_parries.sbatch (balls for the next robot),
                       full_move_chain.sbatch / full_move_chain2.sbatch (the five-robot chain),
                       blender_render.sbatch (Cycles render on a GPU node), readme_media.sbatch (README media),
                       env_mjlab.sh (OSMesa rendering environment)
setup/                 pinned third-party installs, body-model linking
data/retarget/         the retargeted kick (Unitree CSV: xyz, quat xyzw, 29 joints) + stats
```

## Reproduce

Written for a SLURM cluster with NVIDIA GPUs (WPI Turing). Every training run takes ~1–1.5 h on one GPU.
Trained checkpoints are not published, so each policy is trained from the commands below.

### 1. Setup

```bash
bash setup/install.sh        # GVHMR, GMR, mjlab at pinned commits + their environments
source slurm/env_mjlab.sh    # each session: headless rendering (OSMesa) and $MJPY, mjlab's python + this repo's tasks
```

Always run this repo's scripts through `$MJPY`: it registers the `G1-*` tasks from `src/g1kick`.
SLURM jobs post progress to Discord if a webhook is in `.discord_webhook` (optional; skipped otherwise).

### 2. Motions (optional: already in the repo)

The retargeted robot motions are committed in `data/retarget/`, so you can skip to step 3. To rebuild them from video:

- put the clips in `data/clips/`: cut from UEFA's public video
  ["Cristiano Ronaldo overhead kick from all angles!"](https://www.youtube.com/watch?v=Nt8198a0acA) at 25 fps
  (`kick_side` = the pitch-side slow-motion replay; frame ranges are in the CSV names, e.g. `kick_side_f6-92`;
  build-up timeline in [`docs/full_sequence.md`](docs/full_sequence.md));
- link the SMPL-X body model (free licence from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de)):
  `bash setup/link_body_models.sh <folder with models_smplx_v1_1.zip>`;
- `sbatch slurm/stage1_gvhmr.sbatch` (defaults: Ronaldo in `kick_side`) → `data/retarget/kick_side_f6-92_static_75fps.csv`
  (GVHMR's torch 2.3 needs a pre-Blackwell GPU: L40S, A100 or H100).

The get-up and the standing pose also need LAFAN1 (motion capture retargeted to the G1): download `g1/*.csv` from the
[LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) into `data/lafan1_g1/`.

### 3. Train the bicycle kick (airtime curriculum)

The real 0.8 s jump fails from scratch, so train 0.6 s → 0.7 s → 0.8 s, each warm-started from the previous run:

```bash
K=data/retarget/kick_side_f6-92_static_75fps
CSV=${K}_air06.csv CSV_FPS=75 MOTION=kick_air06 RUN_NAME=kick_air06 ITERS=10000 sbatch slurm/stage0_track.sbatch
CSV=${K}_air07.csv CSV_FPS=75 MOTION=kick_air07 RUN_NAME=kick_air07 ITERS=5000 \
  RESUME_RUN='.*_kick_air06' sbatch slurm/stage0_track.sbatch
CSV=${K}.csv       CSV_FPS=75 MOTION=kick_air08 RUN_NAME=kick_air08 ITERS=5000 \
  RESUME_RUN='.*_kick_air07' sbatch slurm/stage0_track.sbatch
```

Each job trains, then evaluates and renders the policy into `outputs/eval/<run>/` (`metrics.json`, `rollout.mp4`).
`RESUME_RUN` is a pattern for a run folder in `logs/rsl_rl/<experiment>/`; its latest checkpoint is used.

### 4. Add the ball, then aim for goal

The ball tasks give the policy extra inputs (ball position/velocity), so widen the kick policy first, then train
the ball stages in order, each warm-started from the previous one (`EXP=g1_kick_ball` for all of them):

```bash
mkdir -p logs/rsl_rl/g1_kick_ball/warmstart
SRC=$(ls -v "$(ls -d logs/rsl_rl/g1_tracking/*_kick_air06 | tail -1)"/model_*.pt | tail -1)   # newest checkpoint
$MJPY tools/expand_checkpoint.py --src "$SRC" \
  --dst logs/rsl_rl/g1_kick_ball/warmstart/model_0.pt --actor-extra 3:3.0 3:6.0 --critic-extra 3:3.0 3:6.0 1:0.5
TASK=G1-Kick-Ball-Flat EXP=g1_kick_ball CSV=${K}_air06.csv CSV_FPS=75 MOTION=kick_air06 RUN_NAME=ball_air06 \
  ITERS=5000 RESUME_RUN=warmstart sbatch slurm/stage0_track.sbatch
```

| Stage | `TASK` | `CSV` (in `data/retarget/`) |
|---|---|---|
| ball, 0.6 → 0.7 → 0.8 s | `G1-Kick-Ball-Flat` | `kick_side_f6-92_static_75fps_air06.csv`, `..._air07.csv`, `kick_side_f6-92_static_75fps.csv` |
| land and lie (fall penalty, hip guard) | `G1-Kick-Ball-Guard-Flat` | `kick_land_lie_75fps.csv` |
| get up, celebrate, hands on hips | `G1-Kick-Ball-Guard-Relax-Flat` | `kick_land_getup_75fps.csv`, then `kick_celebration_hips_75fps.csv` |
| crosses from Carvajal (full move) | `G1-Kick-Ball-Carvajal-Left-Flat` | `kick_celebration_hips_75fps.csv` |

For each next stage, change `TASK`, `CSV`, `MOTION` (a short name, e.g. `kick_land_lie`) and `RUN_NAME`, and set
`RESUME_RUN` to the previous ball run.
Ball runs also get a one-kick goal evaluation (`outputs/eval/<run>_single_kick/`).

### 5. Render in the stadium (Blender 5.1, GPU)

```bash
RUN=$(ls -d logs/rsl_rl/g1_kick_ball/*_<your land-and-lie run> | tail -1)
TASK=G1-Kick-Ball-Guard-Flat CKPT=$(ls -v $RUN/model_*.pt | tail -1) NPZ=data/motions/kick_land_lie.npz \
  OUT=outputs/eval/states ARGS="--single-kick --flight-time-s 5 --seed 7 --dump-states --no-video" \
  sbatch slurm/eval_render.sbatch                                  # one simulated kick, states saved
third_party/mjlab/.venv/bin/python tools/export_blender_scene.py outputs/eval/states   # after that job ends
SCENE=outputs/eval/states/blender NAME=goal_stadium sbatch slurm/blender_render.sbatch   # -> outputs/blender/goal_stadium/
```

(`data/motions/<MOTION>.npz` is written by the training job in step 3/4.)

### 6. The whole move (advanced)

Each player is its own policy, trained like step 3 with `EXP=g1_kick_ball`. The balls each player receives are
committed in `data/crosses/`, so the five can be trained independently:

| Player | `TASK` | `CSV` | `CSV_FPS` |
|---|---|---|---|
| Ronaldo's pass | `G1-Pass-Ball-Flat` | `ronaldo_pass_30fps.csv` | 30 |
| Vázquez's shot | `G1-Shot-FirstTime-Passes-Flat` | `vazquez_shot_30fps.csv` | 30 |
| Buffon's save¹ | `G1-Keeper-Parry-R-Flat` | `buffon_save_30fps.csv` | 30 |
| Carvajal's cross | `G1-Cross-Receive-R-Flat` | `cross_carvajal_full_75fps.csv` | 75 |
| Ronaldo's kick | `G1-Kick-Ball-Carvajal-Left-Flat` | `kick_celebration_hips_75fps.csv` | 75 |

¹ The keeper starts from the trained shot policy (`RESUME_RUN=<shot run>`); from scratch it learned to dive at
everything.

Chaining them through one ball and rendering the scene: `slurm/full_move_chain.sbatch`, then
`slurm/full_move_chain2.sbatch`, then `slurm/blender_render.sbatch` with `ACTORS=`; each script's header lists its
inputs, and [`docs/full_sequence.md`](docs/full_sequence.md) the plan.

## Credits

Built on [GVHMR](https://github.com/zju3dv/GVHMR) (Shen et al., SIGGRAPH Asia 2024),
[GMR](https://github.com/YanjieZe/GMR) (Ze et al.), [mjlab](https://github.com/mujocolab/mjlab)
(Zakka et al.) and [BeyondMimic](https://beyondmimic.github.io/) (Liao et al.), with
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and
[rsl_rl](https://github.com/leggedrobotics/rsl_rl). SMPL-X body models are used under their
licence and are not redistributed. Broadcast frames in `docs/media/hero.gif` are from UEFA's
public "overhead kick from all angles" video (also the source of the camera calibrations in
`data/cameras/`), and those in `docs/media/zidane_reaction.gif` from
public TV clips of the match, shown in reduced form for research commentary; the source videos
are not redistributed.

## License

The code in this repository is released under the [MIT License](LICENSE). It covers this repository's
own code, motions and renders only: GVHMR, GMR, mjlab, MuJoCo Warp and rsl_rl are installed separately
by `setup/install.sh` and keep their own licences, the SMPL-X body models are under the SMPL-X licence,
and the broadcast frames in `docs/media/hero.gif` and `docs/media/zidane_reaction.gif` remain the
property of their rights holders.

<a id="the-whole-move-live"></a>

<p align="center">
  <img src="docs/media/full_move_live.gif" alt="Live wide shot from UEFA's main camera position: Ronaldo's cut-back, Vazquez's first-time shot, Buffon's diving save parried out toward Carvajal on the right wing, all G1 robots" width="100%">
</p>
<p align="center"><sub><b>The whole move, one simulation chain.</b> Ronaldo's cut-back → Vázquez's first-time shot → Buffon's diving save, parried out → it rolls to Carvajal → his cross → Ronaldo's bicycle kick → goal. Five G1 policies, each trained from the match footage, each meeting the ball the previous one actually played (hand-offs within 11 cm), filmed from UEFA's main camera position recovered from the broadcast (above: the live take, up to the ball rolling out to Carvajal). <b><a href="docs/media/full_move_1080p.mp4">▶ Watch the 56 s edit in 1080p</a></b> (<a href="docs/media/full_move.mp4">540p, 8 MB</a>): live take, close-ups of Carvajal's cross and Cristiano's overhead kick, replays from UEFA's angles, the crowd's standing ovation, Zidane.</sub></p>
