# Ronaldo's Bicycle Kick on a Unitree G1 Humanoid

**From one broadcast replay to a physics-simulated humanoid that strikes the ball overhead, with no motion capture.**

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
Then the whole move: five simulated players, one ball, from Ronaldo's cut-back to the goal.

<p align="center">
  <img src="docs/media/full_move_live.gif" alt="Live wide shot from UEFA's main camera position: Ronaldo's cut-back, Vazquez's first-time shot, Buffon's diving save parried out toward Carvajal on the right wing, all G1 robots" width="100%">
</p>
<p align="center"><sub><b>The whole move, one simulation chain.</b> Ronaldo's cut-back → Vázquez's first-time shot → Buffon's diving save, parried out → it rolls to Carvajal → his cross → Ronaldo's bicycle kick → goal. Five G1 policies, each trained from the match footage, each meeting the ball the previous one actually played (hand-offs within 11 cm), filmed from UEFA's main camera position recovered from the broadcast (above: the live take, up to the ball rolling out to Carvajal). <b><a href="docs/media/full_move_1080p.mp4">▶ Watch the 56 s edit in 1080p</a></b> (<a href="docs/media/full_move.mp4">540p, 8 MB</a>): live take, close-ups of Carvajal's cross and Cristiano's overhead kick, replays from UEFA's angles, the crowd's standing ovation, Zidane.</sub></p>

<p align="center">
  <img src="docs/media/hero.gif" alt="Broadcast replay, GVHMR 3D body reconstruction, kinematic G1 retarget, and the trained G1 policy striking a crossed ball in physics simulation, synchronised" width="100%">
</p>
<p align="center"><sub>Left to right: broadcast replay · 3D human reconstruction (GVHMR) · motion retargeted to the G1 · trained RL policy in MuJoCo physics (real 0.8 s jump) meeting a crossed ball overhead (green ghost = reference). Shown at the replay's 3× slow motion.</sub></p>

<p align="center">
  <img src="docs/media/stadium_replay.gif" alt="Path-traced slow-motion replay in a floodlit stadium: the G1 jumps and strikes the crossed ball overhead in front of a packed stand" width="100%">
</p>
<p align="center"><sub>The same policy, path-traced in Blender Cycles inside a procedural night-match stadium (~35k spectators, floodlit roofs, LED boards) and cut like a TV replay. Nothing is animated by hand: every robot pose and the ball come straight from the MuJoCo simulation of one real-speed kick. <b><a href="docs/media/goal_and_celebration.mp4">▶ Watch the full 30 s edit</a></b> (Carvajal's cross, the live goal, three slow-motion replays, then the celebration). Pipeline: <code>--dump-states</code> → <a href="tools/export_blender_scene.py"><code>export_blender_scene.py</code></a> → <a href="tools/blender_render.py"><code>blender_render.py</code></a> + <a href="tools/blender_stadium.py"><code>blender_stadium.py</code></a>.</sub></p>

<p align="center">
  <img src="docs/media/cross_to_goal.gif" alt="Two G1 robots in one path-traced scene: one runs in and crosses the ball, the other meets it with a bicycle kick and scores" width="80%">
</p>
<p align="center"><sub>Two policies, one ball: a second G1 plays Carvajal (his dribble and cut-back cross reconstructed from the close-up replay) and its simulated cross flies into Ronaldo-bot's bicycle kick.</sub></p>

<p align="center">
  <img src="docs/media/stance.gif" alt="Path-traced close-up: after the celebration run the G1 stands still with both hands on its hips in front of the floodlit stands" width="80%">
</p>
<p align="center"><sub>After the goal: the robot gets up, jogs off with both arms spread wide and runs along the touchline pointing a finger to the sky, as Ronaldo did in Turin (reconstructed from the broadcast), then stops in his stance, hands on hips.</sub></p>

<p align="center">
  <img src="docs/media/zidane_reaction.gif" alt="Left: Zidane on the touchline puts a hand on his head, then applauds. Right: the G1 policy doing the same in physics simulation, in sync" width="80%">
</p>
<p align="center"><sub>And on the touchline: Zidane, hand on his head in disbelief, then applauding. Reconstructed from two waist-up TV close-ups (left) and tracked by a G1 policy in physics (right), in sync.</sub></p>

## Highlights

| | |
|---|---|
| **Real-speed bicycle kick** | **87.9%** of 10 s evaluation episodes completed (~8 consecutive kicks each) with the real 0.8 s airtime, vs **0%** when trained from scratch: an airtime curriculum made it learnable |
| **Overhead strike on a crossed ball, at real speed** | **88.7%** of episodes strike a lofted cross inside a ±0.15 s window with the real 0.8 s jump; reward shaping took strikes from 19.5% to 90.6% |
| **Goals in simulation** | Single real-speed kicks score **87.1%** of the time into a FIFA-size goal 11 m away, at **14.7 m/s** (from 0.8% and 1.7 m/s): on-target and power rewards on the predicted ball path, a realistic ball bounce, and a guard against a leg-twisting reward hack |
| **Gets up and celebrates like Ronaldo** | One 18 s policy: kick → land → get up → Ronaldo's arms-wide jog and touchline run (extracted from the match footage) → standing still, hands on hips. **96.5%** of evaluation episodes complete without a fall, 79% goals |
| **Carvajal's cross → Ronaldo's kick** | A second G1 learns Carvajal's dribble and cut-back cross from the replay: **100%** strikes at 10.2 m/s, median **0.52 m** from the strike point. Ronaldo-bot scores **86%** of those simulated crosses (95% strikes) |
| **Zidane's reaction on the touchline** | Real Madrid's coach, hand on his head in disbelief, then applauding, reconstructed from waist-up TV close-ups with contact-aware arm IK: **100%** of episodes without a fall, **3.5 cm** body error |
| **The whole move, as one chain** | Ronaldo's pass → Vázquez's shot → Buffon's save → Carvajal's cross → the kick: five policies chained by the ball itself. Passes **100%** delivered, shots **44%** struck, saves **47%** (none conceded) and parried out to Carvajal, crosses **96%** struck, then **48%** goals. Each robot is placed by the ball it receives |
| **UEFA's camera angles** | Five broadcast cameras (main, high near/far side, reverse, behind the goal) recovered from the pitch markings in the all-angles video (2–26 px reprojection); the render films the simulation from them, in a stadium of ~35k G1 spectators who rise for a standing ovation |
| **No mocap, one camera** | Monocular 3D reconstruction from a moving, zooming broadcast camera, fixed with physics: slow-motion detection, contact-pinned run-up, ballistic flight |
| **Scale** | 4096 parallel MuJoCo-Warp environments on one GPU, ~127k sim steps/s; each policy trains in ~1–1.5 h |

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

<p align="center">
  <img src="docs/media/ovation.gif" alt="Telephoto on the stand: tens of thousands of G1 robot spectators standing and clapping, some with hands on their heads" width="70%">
</p>
<p align="center"><sub>The Juventus fans rise for Ronaldo: ~35k G1 spectators (poses from the Zidane policy's applause), seated until the goal, then clapping or holding their heads.</sub></p>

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

- **The replay is in slow motion.** Timing the same moments on the live broadcast (takeoff →
  ball contact 0.32 s, airtime ≈ 0.8 s) showed the replay is ~3× slow motion, so the motion is
  treated as 75 fps. At face value (25 fps) the robot would need 1.8 s of hang time.
- **Monocular height drift.** The broadcast camera moves and zooms (likely a cable cam), so GVHMR's
  visual odometry fails and a rotation-only bundle adjustment ([`tools/broadcast_vo.py`](tools/broadcast_vo.py))
  doesn't fit either. The reconstruction is run camera-static and the root is rebuilt from physics:
  the lowest point on the ground through the run-up, and the centre of mass on a ballistic arc
  (gravity + measured airtime) in flight. Joint angles are untouched.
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
slurm/                 cluster jobs: stage1_gvhmr.sbatch (video -> robot motion), stage0_track.sbatch (train/eval),
                       eval_render.sbatch (re-render a checkpoint), blender_render.sbatch (Cycles render on a GPU node)
setup/                 pinned third-party installs, body-model linking
data/retarget/         the retargeted kick (Unitree CSV: xyz, quat xyzw, 29 joints) + stats
```

## Reproduce

```bash
bash setup/install.sh                                # GVHMR, GMR, mjlab at pinned commits (+ envs)
bash setup/link_body_models.sh <dir with models_smplx_v1_1.zip>   # SMPL-X licence required
sbatch slurm/stage1_gvhmr.sbatch                     # clip -> 3D human -> G1 motion (+ side-by-side video)
# motion tracking, airtime curriculum
STAGE=2 MOTION=kick_air06 CSV=data/retarget/kick_side_f6-92_static_75fps_air06.csv CSV_FPS=75 \
  ITERS=10000 sbatch slurm/stage0_track.sbatch
STAGE=2 MOTION=kick_air07 CSV=data/retarget/kick_side_f6-92_static_75fps_air07.csv CSV_FPS=75 \
  ITERS=5000 RESUME_RUN=<air06 run> RESUME_CKPT=<last model_*.pt> sbatch slurm/stage0_track.sbatch
# ball task (warm start: widen the kick policy's inputs first)
python tools/expand_checkpoint.py --src <kick model.pt> --dst logs/rsl_rl/g1_kick_ball/warmstart/model.pt \
  --actor-extra 3:3.0 3:6.0 --critic-extra 3:3.0 3:6.0 1:0.5
STAGE=3 TASK=G1-Kick-Ball-Flat EXP=g1_kick_ball MOTION=kick_air06 CSV=... CSV_FPS=75 ITERS=5000 \
  RESUME_RUN=warmstart RESUME_CKPT=model.pt sbatch slurm/stage0_track.sbatch
# path-traced render of one rollout (Blender 5.1, GPU)
python tools/eval_render_local.py --task G1-Kick-Ball-Guard-Flat --checkpoint-file <model.pt> \
  --motion-file data/motions/kick_land_lie.npz --single-kick --flight-time-s 5 --seed 7 \
  --dump-states --no-video --output-dir outputs/eval/states
python tools/export_blender_scene.py outputs/eval/states
SCENE=outputs/eval/states/blender NAME=goal_stadium sbatch slurm/blender_render.sbatch
# the whole move: chain the trained policies by their balls, then render with UEFA's cameras
CKPT_PASS=... CKPT_SHOT=... CKPT_KEEPER=... sbatch slurm/full_move_chain.sbatch          # pass -> shot -> save
CKPT_KEEPER=<keeper6> CKPT_CARV=<carvajal_receive3_r> OUT=outputs/eval/full_move4 \
  sbatch slurm/full_move_chain2.sbatch                                                 # -> Carvajal -> kick
ACTORS=outputs/eval/full_move4/actors.json NAME=full_move \
  ARGS="--uefa-cameras data/cameras --humanoid-crowd outputs/crowd --ovation 1.0" sbatch slurm/blender_render.sbatch
```

Written for a SLURM cluster (WPI Turing): MuJoCo renders with OSMesa
(`slurm/env_mjlab.sh`); the GVHMR env (torch 2.3 + cu121) needs a pre-Blackwell GPU (L40S/A100/H100).

## Roadmap

- [x] Video → 3D human → G1 motion, physically consistent
- [x] Motion-tracking policy at the real airtime (curriculum)
- [x] Crossed ball + overhead strike (0.6 s airtime)
- [x] Ball task carried up the curriculum to the real 0.8 s airtime (88.7% strikes)
- [x] Goal frame + simulated goals metric; aimed shots: 0.8% → 41.8% goals
- [x] Harder shots (14.7 m/s) at a physical goal frame: 87.1% goals
- [x] Landing from the close-up angle: kick → land → lie (93.4%)
- [x] Getting back up after the landing (91.8%)
- [x] Ronaldo's celebration from the footage, ending in his hands-on-hips stance (96.5%)
- [x] Carvajal's cross by a second G1, linked to the bicycle kick: 86% goals
- [x] Zidane's reaction on the touchline: hand on head, then applause (100%)
- [x] Goalkeeper: Buffon's diving save, parried out (47% saved, none conceded)
- [x] The full move as one chain: Ronaldo → Vázquez → Buffon → Carvajal's cross → bicycle kick (48% goals)
- [x] UEFA's camera angles (calibrated from the broadcast) and a crowd of G1 robots giving a standing ovation
- [ ] Ronaldo adjusting his run-up live to each cross (instead of starting on its path)
- [ ] Buffon simulated through the kick (now one held pose); the real recycling of the ball between save and cross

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

<p align="center">
  <img src="docs/media/full_move_live.gif" alt="Live wide shot from UEFA's main camera position: Ronaldo's cut-back, Vazquez's first-time shot, Buffon's diving save parried out toward Carvajal on the right wing, all G1 robots" width="100%">
</p>
<p align="center"><sub>Five G1 policies, one ball: the build-up of Ronaldo's goal in Turin, live from UEFA's main camera position. <b><a href="docs/media/full_move_1080p.mp4">▶ The full 56 s edit in 1080p</a></b>.</sub></p>
