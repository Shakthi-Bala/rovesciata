# ronaldo_bicycle_kick_Unitree_G1

Make a simulated Unitree G1 reproduce Cristiano Ronaldo's bicycle kick vs Juventus
(UCL quarter-final, 3 Apr 2018) — from broadcast video, no mocap.

```
broadcast video ──GVHMR──▶ SMPL-X motion ──GMR──▶ G1 joint trajectory (CSV)
                                                  │
                                       mjlab csv_to_npz (FK)
                                                  ▼
                         BeyondMimic-style tracking policy (PPO, mjlab / MuJoCo Warp)
```

## Stages

| Stage | Goal | Status |
|---|---|---|
| 0 | Train BeyondMimic tracking on G1 with a provided LAFAN1 motion | done: 99.6% success, r-MPKPE 3.3 cm |
| 1 | Extract the kick from video (GVHMR), retarget (GMR), inspect in MuJoCo | done: `data/retarget/kick_side_f6-92_static_75fps.csv` |
| 2 | Train a tracking policy on the kick | done: real 0.8 s airtime 87.9% via curriculum 0.6→0.7→0.8 s (0% from scratch) |
| 3 | Add the ball; reward contact timing + shot direction | in progress: 90.6% strikes, 6.6 m/s to goal at 0.6 s airtime; curriculum to 0.8 s running |
| 4 | Full sequence (pass, cross, kick, crowd) | |

## Source footage

`data/videos/ronaldo_all_angles.mp4` — UEFA "Cristiano Ronaldo overhead kick from all angles"
(youtube.com/watch?v=Nt8198a0acA, 1080p, 25 fps). Not committed.

| Clip | Range (s) | Frames | Notes |
|---|---|---|---|
| `data/clips/kick_side.mp4` | 105.60–109.32 | 93 | wide side camera, pans/zooms; Ronaldo enters ~f20, strike ~f64–80, landing cut off |
| `data/clips/kick_closeup.mp4` | 68.80–72.00 | 80 | close-up of strike + landing + get-up (backup for landing) |

## Layout

- `setup/install.sh` — clones pinned `third_party/` repos, builds envs, fetches GVHMR checkpoints
- `setup/link_body_models.sh` — links licensed SMPL/SMPL-X models into GVHMR + GMR
- `slurm/` — job scripts (`env_mjlab.sh` holds the cluster GL workaround)
- `tools/` — our scripts:
  - `csv_to_npz_local.py` — mjlab motion conversion without WandB (saves locally)
  - `eval_render_local.py` — headless eval metrics + mp4 for a local checkpoint
  - `gl_run.py` — launcher that makes MuJoCo's OSMesa backend import correctly
  - `plot_training.py` — tensorboard curves → PNG
  - `notify.py` — progress posts to Discord (webhook in gitignored `.discord_webhook`)

## Cluster notes (WPI Turing)

- GPU nodes have no libglvnd `libEGL.so.1` → MuJoCo renders with OSMesa
  (`MUJOCO_GL=osmesa`, libs from `/scratch/$USER/envs/osmesa`). With osmesa, PyOpenGL must
  be imported before mujoco — `tools/gl_run.py` does that.
- GVHMR env uses torch 2.3+cu121 → run it on L40S/A100/H100, not the Blackwell RTX Pro 6000.
- mjlab uses torch 2.14+cu130 (driver 595 on the nodes is fine).

## Stage 1 result

`data/retarget/kick_side_f6-92_static_75fps.csv` — 87 frames, 1.16 s real time, Unitree CSV
convention (xyz, quat xyzw, 29 joints) for `slurm/stage0_track.sbatch` with `CSV_FPS=75`.
Run-up on the ground, takeoff frame 40, kick (foot highest) frame 64; clip ends mid-fall.
Physics-root numbers: takeoff COM vz 3.15 m/s, COM apex gain 0.51 m, horizontal 1.8 m/s —
human-athletic, likely beyond G1; expect to need a gentler variant (shorter `--airtime`).

## Gotchas found so far

- **The kick_side shot is a ~3x slow-motion replay.** Live broadcast (16.9→17.22 s): takeoff→ball
  contact 0.32 s, airtime ~0.8 s; the replay takes ~21 frames takeoff→contact. Treated as 75 fps.
  At 25 fps the motion would need ~1.8 s of hang time.
- **Height drift:** GVHMR (static-camera mode on a moving camera) drifts ~0.9 m downward over the
  clip. `retarget_gvhmr.py --physics-root` rebuilds the root: lowest point on the ground during the
  run-up, ballistic COM in flight (gravity + live-measured airtime). Joint angles untouched.
- **Moving camera:** kick_side is a moving, zooming camera (likely cable cam); GVHMR's SimpleVO crashes and
  rotation-only VO (`tools/broadcast_vo.py`) doesn't fit, so GVHMR runs in static-camera mode.
- **SMPL not needed:** `tools/gvhmr_demo.py` renders GVHMR's videos with the SMPL-X mesh when
  SMPL_NEUTRAL.pkl is absent (the model itself only needs SMPL-X).
- GVHMR's demo relabels every input as 30 fps; frames map 1:1, so the true motion rate is set
  only at retarget time (`--fps`, 75 for kick_side).
- GVHMR keeps the *longest* person track; in this clip that need not be Ronaldo, so his
  boxes are selected explicitly.

## Results log (2026-10-15)

| Run | Motion airtime | Init | Success | r-MPKPE | Ball strikes | Ball → goal |
|---|---|---|---|---|---|---|
| dance1_subject2 (stage 0) | – | scratch | 99.6% | 3.3 cm | – | – |
| kick A | 0.8 s | scratch | 0% | – | – | – |
| kick B | 0.6 s | scratch | 79% | 12.9 cm | – | – |
| kick 0.7 | 0.7 s | kick B | 88.7% | 12.9 cm | – | – |
| kick 0.8 ft | 0.8 s | kick 0.7 | 87.9% | 13.8 cm | – | – |
| ball run 1 (contact reward) | 0.6 s | kick B widened | 68% | 13.1 cm | 19.5% | 1.25 m/s |
| ball run 2 (+ proximity reward) | 0.6 s | ball run 1 | 79% | 13.4 cm | 90.6% | 6.6 m/s |

Success = 10 s episode without early termination (~8 kick cycles); ball strikes = episodes with a
kicking-foot/ball contact inside the strike window; ball → goal = mean of max ball speed toward goal.
