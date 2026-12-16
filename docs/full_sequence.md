# The full move: plan and status

Goal: one simulated scene with the whole goal, every robot a physics policy and one ball
handed between them: **Ronaldo's cut-back → Vázquez's shot → Buffon's save → Carvajal's cross →
the bicycle kick → celebration**, with Zidane on the touchline and the Juventus fans applauding.

## Timeline (UEFA "overhead kick from all angles", 25 fps)

| Live (s) | Event | Best footage |
|---|---|---|
| 3.5–5.5 | Ronaldo runs onto a through ball; Buffon rushes out, a defender slides | live wide (`buildup_live`) |
| 5.5–8.5 | Ronaldo takes it past them, chases it toward the byline (left of the box) | live wide |
| ~8.9 | Ronaldo's cut-back pass | close replay 48.8–50.6 (`buildup_close`), live |
| ~10.5 | Vázquez's first-time shot | behind-goal replay 50.8–53.2 (`save_behind`, real speed), live |
| ~11.0 | Buffon, recovering toward his goal, dives and saves | behind-goal replay (real speed: shot→save 0.48 s vs 0.5 s live) |
| 11–16 | ball worked out right to Carvajal, his cut-back cross | existing: `cross_carvajal` |
| ~17 | bicycle kick, goal | existing: `kick_side` / `kick_closeup` |
| after | celebration, hands on hips; Zidane; fans | existing: celebration, `zidane_*`; crowd in Blender |

## Plan

1. **Motion** (GVHMR → GMR, as before): Ronaldo's dribble + cut-back, Vázquez's shot, Buffon's
   recovery + dive. Reference = stand → jog in → action → recover/stop, like Carvajal's.
2. **Policies** (mjlab, one per role):
   - Ronaldo's pass: crosser task (`src/g1kick/cross.py`) with a ground-pass target at Vázquez.
   - Vázquez's shot: crosser task with the target inside the goal (the save decides the outcome).
   - Buffon's dive: new keeper task: the recorded shot is replayed at him, reward hand/arm
     contact with the ball, plus a fall-friendly landing (no fall penalty while diving).
3. **Hand-offs**: recorded ball states (as for the cross): pass → Vázquez's strike point,
   shot → Buffon, save → edit cut to Carvajal's dribble (the 5 s of recycling in between is cut).
4. **Render**: Blender multi-robot scene (N partners), team colours, crowd applause animation,
   Zidane on the touchline; edit like a broadcast (live wide, then replays).

## Status

- [x] Timeline + clips cut (`data/clips/buildup_live`, `buildup_close`, `save_behind`)
- [x] GVHMR + retarget: Ronaldo's cut-back (`buildup_close` track 11, real time), Vázquez's shot
      (`save_behind` track 12), Buffon's recovery + dive (`save_behind` track 2, real time:
      shot -> save 0.48 s vs 0.5 s live)
- [x] References (relaxed stand, no T-pose arms): `ronaldo_pass_30fps` (strike 1.97 s),
      `vazquez_shot_30fps` (jog in, strike 2.73 s), `buffon_save_30fps` (set 2.3 s, take-off 2.6 s,
      save 2.9 s, lands 3.2 s)
- [x] Tasks: `G1-Pass-Ball-Flat`, `G1-Shot-FirstTime-Flat`, `G1-Keeper-Save-Flat` (`src/g1kick/buildup.py`)
- [x] Policies: pass (100 % delivered), first-time shot on Ronaldo's recorded passes (44 % struck),
      keeper with fall penalty + parry toward Carvajal (47 % saved, none conceded), Carvajal crossing
      the recorded parries (96 % struck), kick retrained on front-left crosses (48 % goals in the chain).
      keeper1 crashed on a constraint buffer overflow in the dive; keeper1c-3 dove at everything until
      the fall penalty (see the README, "Chaining five robots through one ball")
- [x] Chain + scene tooling: `handoff_xform.py` (checked against the Carvajal -> Ronaldo render),
      `slurm/full_move_chain.sbatch`, `assemble_full_move.py`, `extract_env.py`
- [x] Render: `blender_render --actors` (N robots), build-up / replay / Zidane / ovation shots,
      crowd standing ovation (`blender_stadium.applause`)
- [x] Chain evaluation (`slurm/full_move_chain2.sbatch`, `tools/assemble_full_chain.py`: hand-offs within
      11 cm), full-move render with UEFA's calibrated cameras (`data/cameras/`), README
