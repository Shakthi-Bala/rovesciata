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
- [ ] Player tracks + GVHMR for Ronaldo (cut-back), Vázquez (shot), Buffon (dive)
- [ ] Retarget + references
- [ ] Passer, shooter, keeper policies
- [ ] Ball hand-offs, joint evaluation
- [ ] Multi-robot render with crowd + Zidane
