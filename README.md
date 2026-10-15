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
| 0 | Train BeyondMimic tracking on G1 with a provided LAFAN1 motion | in progress |
| 1 | Extract the kick from video (GVHMR), retarget (GMR), inspect in MuJoCo | in progress — needs SMPL/SMPL-X models |
| 2 | Train a tracking policy on the kick (back/hand landing contacts allowed) | |
| 3 | Add the ball; reward contact timing + shot direction | |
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

## Gotchas found so far

- GVHMR's demo re-encodes input at a hardcoded 30 fps; our clip is 25 fps, so its output is
  treated as 25 fps downstream (otherwise the kick plays 1.2× fast).
- GVHMR keeps the *longest* person track; in this clip that need not be Ronaldo, so his
  boxes are selected explicitly.
