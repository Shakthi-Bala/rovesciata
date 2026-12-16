"""Broadcast-style Cycles video of a dumped rollout: the G1, ball and goal from the simulation in a
procedural night-match stadium (tools/blender_stadium.py), cut like a TV goal: live wide shot,
then slow-motion replays from three angles.

  # 1. states:  eval_render_local.py ... --dump-states --no-video --output-dir outputs/eval/<run>
  # 2. scene:   third_party/mjlab/.venv/bin/python tools/export_blender_scene.py outputs/eval/<run>
  # 3. render (GPU node; see slurm/blender_render.sbatch):
  blender -b --factory-startup -P tools/blender_render.py -- \
      --scene outputs/eval/<run>/blender --out outputs/blender/<name> [--preview] [--only live]

Nothing is animated by hand: every robot link, the ball and the goal follow the simulated states
(50 Hz), keyframed linearly so slow-motion shots sample them at sub-frames. The stadium is built in
the goal's frame (goal line x = 0, field toward -x), so the strike point 11 m out sits on the
penalty spot. Output: PNG frames at 50 fps + shots.json (cut points, for the REPLAY caption).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_stadium  # noqa: E402

FPS = 50  # output frame rate (= sim rate, so real-time shots step one sim frame per frame)


def args():
  ap = argparse.ArgumentParser()
  ap.add_argument("--scene", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--samples", type=int, default=128)
  ap.add_argument("--res", default="1920x1080")
  ap.add_argument("--preview", action="store_true", help="one still per shot (look-dev)")
  ap.add_argument("--only", default=None, help="comma-separated shot names")
  ap.add_argument("--exposure", type=float, default=-0.6)
  ap.add_argument("--skip-existing", action="store_true", help="resume: keep already rendered frames")
  ap.add_argument("--partner", type=Path, default=None,
                  help="second rollout (exported crosser scene): Carvajal's cross into this kick")
  ap.add_argument("--partner-xform", type=Path, default=None,
                  help="json: R, t (partner -> this scene), k0 (scene frames before this rollout starts), "
                       "partner_strike_frame")
  ap.add_argument("--actors", type=Path, default=None,
                  help="json {kicker_k0, actors: [...]}: more robots in the kicker's frame (see add_actor)")
  ap.add_argument("--ovation", type=float, default=None,
                  help="seconds after the ball crosses the line when the crowd stands and applauds")
  ap.add_argument("--humanoid-crowd", default=None,
                  help="tools/make_crowd_poses.py output dir: G1 robots as spectators (seated, then a standing ovation)")
  ap.add_argument("--uefa-cameras", default=None,
                  help="data/cameras: UEFA's calibrated camera positions/zooms and the all-angles edit")
  ap.add_argument("--cpu", action="store_true")
  return ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


# ------------------------------------------------------------------------------------- materials
def principled(name, color, rough=0.5, metal=0.0, coat=0.0):
  m = bpy.data.materials.new(name)
  m.use_nodes = True
  b = m.node_tree.nodes["Principled BSDF"]
  b.inputs["Base Color"].default_value = (*color, 1)
  b.inputs["Roughness"].default_value = rough
  b.inputs["Metallic"].default_value = metal
  if coat:
    b.inputs["Coat Weight"].default_value = coat
  return m, b


def node(nt, kind, **inputs):
  n = nt.nodes.new(kind)
  for k, v in inputs.items():
    if k.startswith("_"):
      setattr(n, k[1:], v)
    else:
      n.inputs[k].default_value = v
  return n


def ball_material():
  m, b = principled("ball", (0.95, 0.95, 0.95), rough=0.35, coat=0.4)
  nt = m.node_tree
  L = nt.links
  tc = node(nt, "ShaderNodeTexCoord")
  vor = node(nt, "ShaderNodeTexVoronoi", Scale=6.0, Randomness=0.35)
  L.new(tc.outputs["Object"], vor.inputs["Vector"])
  edge = node(nt, "ShaderNodeTexVoronoi", _feature="DISTANCE_TO_EDGE", Scale=6.0, Randomness=0.35)
  L.new(tc.outputs["Object"], edge.inputs["Vector"])
  # some panels dark (like the classic ball), seams as thin grey lines
  sep = node(nt, "ShaderNodeSeparateColor")
  L.new(vor.outputs["Color"], sep.inputs[0])
  dark = node(nt, "ShaderNodeMath", _operation="GREATER_THAN")
  dark.inputs[1].default_value = 0.72
  L.new(sep.outputs[0], dark.inputs[0])
  mix = node(nt, "ShaderNodeMix", _data_type="RGBA")
  mix.inputs["A"].default_value = (0.93, 0.93, 0.93, 1)
  mix.inputs["B"].default_value = (0.03, 0.03, 0.05, 1)
  L.new(dark.outputs[0], mix.inputs["Factor"])
  seam = node(nt, "ShaderNodeMath", _operation="LESS_THAN")
  seam.inputs[1].default_value = 0.025
  L.new(edge.outputs["Distance"], seam.inputs[0])
  mix2 = node(nt, "ShaderNodeMix", _data_type="RGBA")
  mix2.inputs["B"].default_value = (0.25, 0.25, 0.27, 1)
  L.new(seam.outputs[0], mix2.inputs["Factor"])
  L.new(mix.outputs["Result"], mix2.inputs["A"])
  L.new(mix2.outputs["Result"], b.inputs["Base Color"])
  return m


def net_material(cell=0.12, string=0.014):
  """White strings on a UV grid in metres (panels are built with metric UVs); holes transparent."""
  m = bpy.data.materials.new("net")
  m.use_nodes = True
  nt = m.node_tree
  L = nt.links
  nt.nodes.remove(nt.nodes["Principled BSDF"])
  out = nt.nodes["Material Output"]
  uv = node(nt, "ShaderNodeTexCoord")
  sep = node(nt, "ShaderNodeSeparateXYZ")
  L.new(uv.outputs["UV"], sep.inputs[0])
  lines = []
  for ax in ("X", "Y"):
    d = node(nt, "ShaderNodeMath", _operation="DIVIDE")
    d.inputs[1].default_value = cell
    L.new(sep.outputs[ax], d.inputs[0])
    f = node(nt, "ShaderNodeMath", _operation="FRACT")
    L.new(d.outputs[0], f.inputs[0])
    lt = node(nt, "ShaderNodeMath", _operation="LESS_THAN")
    lt.inputs[1].default_value = string / cell
    L.new(f.outputs[0], lt.inputs[0])
    lines.append(lt)
  mx = node(nt, "ShaderNodeMath", _operation="MAXIMUM")
  L.new(lines[0].outputs[0], mx.inputs[0])
  L.new(lines[1].outputs[0], mx.inputs[1])
  diff = node(nt, "ShaderNodeBsdfDiffuse", Color=(0.9, 0.9, 0.9, 1))
  tr = node(nt, "ShaderNodeBsdfTransparent")
  mixs = nt.nodes.new("ShaderNodeMixShader")
  L.new(mx.outputs[0], mixs.inputs[0])
  L.new(tr.outputs[0], mixs.inputs[1])
  L.new(diff.outputs[0], mixs.inputs[2])
  L.new(mixs.outputs[0], out.inputs["Surface"])
  return m


# ------------------------------------------------------------------------------------- geometry
def mesh_obj(name, verts, faces, uvs=None, mat=None, parent=None):
  me = bpy.data.meshes.new(name)
  me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
  if uvs is not None:
    layer = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
      for li in poly.loop_indices:
        layer.data[li].uv = uvs[me.loops[li].vertex_index]
  me.update()
  ob = bpy.data.objects.new(name, me)
  bpy.context.scene.collection.objects.link(ob)
  if mat:
    ob.data.materials.append(mat)
  if parent:
    ob.parent = parent
  return ob


def goal_net(parent, mat, w=3.66, h=2.44, d=2.0, back=0.6):
  hb = back * h
  panels = {
    "net_back": ([(d, -w, 0), (d, w, 0), (d, w, hb), (d, -w, hb)], lambda p: (p[1], p[2])),
    "net_roof": ([(0, -w, h), (0, w, h), (d, w, hb), (d, -w, hb)],
                 lambda p: (p[1], math.hypot(p[0], h - p[2]))),
    "net_l": ([(0, -w, 0), (d, -w, 0), (d, -w, hb), (0, -w, h)], lambda p: (p[0], p[2])),
    "net_r": ([(0, w, 0), (d, w, 0), (d, w, hb), (0, w, h)], lambda p: (p[0], p[2])),
  }
  for name, (verts, uvf) in panels.items():
    ob = mesh_obj(name, verts, [[0, 1, 2, 3]], uvs=[uvf(v) for v in verts], mat=mat, parent=parent)
    # subdivide so the net can sag a little (simple, static)
    ob.modifiers.new("solid", "SOLIDIFY").thickness = 0.004


def capsule(name, radius, half, mat):
  bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=2 * half, vertices=32)
  cyl = bpy.context.object
  parts = [cyl]
  for s in (-1, 1):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=32, ring_count=16, location=(0, 0, s * half))
    parts.append(bpy.context.object)
  for p in parts:
    p.select_set(True)
  bpy.context.view_layer.objects.active = cyl
  bpy.ops.object.join()
  cyl.name = name
  bpy.ops.object.shade_smooth()
  cyl.data.materials.append(mat)
  return cyl


def smooth(ob, angle=0.6):
  bpy.context.view_layer.objects.active = ob
  for o in bpy.context.selected_objects:
    o.select_set(False)
  ob.select_set(True)
  try:
    bpy.ops.object.shade_smooth_by_angle(angle=angle)
  except Exception:
    bpy.ops.object.shade_smooth()


# ------------------------------------------------------------------------------------- camera
def ease(x):
  x = min(max(x, 0.0), 1.0)
  return x * x * (3 - 2 * x)


def smooth_track(p, k=7):
  out = p.copy()
  for i in range(len(p)):
    out[i] = p[max(0, i - k):i + k + 1].mean(0)
  return out




def look_at(cam, loc, target):
  cam.location = Vector(loc)
  cam.rotation_mode = "QUATERNION"
  cam.rotation_quaternion = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")


def damped(points, tau_frames):
  """Exponential smoothing forward and backward (zero lag): a steady camera operator."""
  out = points.copy()
  a = 1.0 / max(tau_frames, 1.0)
  for i in range(1, len(out)):
    out[i] = out[i - 1] + a * (points[i] - out[i - 1])
  for i in range(len(out) - 2, -1, -1):
    out[i] = out[i + 1] + a * (out[i] - out[i + 1])
  return out


def compositor(sc):
  """Depth haze from the mist pass (stands across the pitch sit in floodlit air) + bloom."""
  bpy.context.view_layer.use_pass_mist = True
  w = sc.world.mist_settings
  w.start, w.depth, w.falloff = 55.0, 220.0, "QUADRATIC"
  ng = bpy.data.node_groups.new("comp", "CompositorNodeTree")
  ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
  sc.compositing_node_group = ng
  rl = ng.nodes.new("CompositorNodeRLayers")
  fac = ng.nodes.new("ShaderNodeMath")
  fac.operation = "MULTIPLY"
  fac.inputs[1].default_value = 0.18
  ng.links.new(rl.outputs["Mist"], fac.inputs[0])
  mix = ng.nodes.new("ShaderNodeMix")
  mix.data_type = "RGBA"
  mix.inputs["B"].default_value = (0.075, 0.085, 0.11, 1)
  ng.links.new(fac.outputs[0], mix.inputs["Factor"])
  ng.links.new(rl.outputs["Image"], mix.inputs["A"])
  glare = ng.nodes.new("CompositorNodeGlare")
  glare.inputs["Type"].default_value = "Bloom"
  glare.inputs["Threshold"].default_value = 4.0
  glare.inputs["Strength"].default_value = 0.6
  glare.inputs["Size"].default_value = 0.5
  ng.links.new(mix.outputs["Result"], glare.inputs["Image"])
  out = ng.nodes.new("NodeGroupOutput")
  ng.links.new(glare.outputs["Image"], out.inputs[0])


def main():
  a = args()
  meta = json.loads((a.scene / "scene.json").read_text())
  P = np.load(a.scene / "poses.npz")
  pos, quat = P["pos"], P["quat"]
  T = len(pos)
  dt = meta["dt"]
  ball = pos[:, meta["ball_geom"]]
  pelvis = pos[:, meta["pelvis_geom"]]
  gc = np.array(meta["goal_center_m"])
  gd = np.array(meta["goal_dir"])
  gd[2] = 0
  gd /= np.linalg.norm(gd)
  lat = np.array([-gd[1], gd[0], 0.0])
  R = Matrix(((gd[0], lat[0], 0), (gd[1], lat[1], 0), (0, 0, 1)))
  to_sim = Matrix.Translation(Vector((gc[0], gc[1], 0))) @ R.to_4x4()  # pitch frame -> sim frame

  def P2S(p):  # pitch-frame point -> sim frame
    return np.array(to_sim @ Vector(p))

  def S2P(p):
    return np.array(to_sim.inverted() @ Vector(p))

  bv = np.diff(ball, axis=0) / dt
  sg = bv[:, :2] @ gd[:2]  # ball speed toward the goal
  rise = sg[3:] - sg[:-3]  # the strike can spread over two steps (ball22: 3.8 -> 7.8 -> 11.7 m/s)
  hits = np.nonzero(rise > 4.0)[0]
  if len(hits):
    k0 = int(hits[0])
    strike = k0 + int(np.argmax(np.diff(sg)[k0:k0 + 4])) + 1  # the biggest single-step jump in that window
  else:  # no clear strike (a miss or a ball-less rollout): cut around the largest single-step change
    strike = int(np.argmax(np.diff(sg))) + 1 if len(sg) > 1 else 0
    print(f"[blender] warning: no strike found (ball speed toward goal never rose by 4 m/s); using frame {strike}")
  past = (ball[:, :2] - gc[:2]) @ gd[:2]
  crossed = np.nonzero(past > 0.11)[0]
  goal_f = int(crossed[crossed > strike][0]) if len(crossed[crossed > strike]) else min(T - 1, strike + 50)
  print(f"[blender] {T} sim frames, strike {strike}, ball over the line {goal_f}")

  # ---------------------------------------------------------------- scene
  bpy.ops.wm.read_factory_settings(use_empty=True)
  sc = bpy.context.scene
  sc.render.engine = "CYCLES"
  rx, ry = (int(v) for v in a.res.split("x"))
  sc.render.resolution_x, sc.render.resolution_y = rx, ry
  sc.render.fps = FPS
  sc.cycles.samples = a.samples
  sc.cycles.use_denoising = True
  sc.cycles.max_bounces = 6
  sc.render.use_motion_blur = True
  sc.render.use_persistent_data = True
  sc.view_settings.view_transform = "AgX"
  sc.view_settings.exposure = a.exposure
  try:
    sc.view_settings.look = "AgX - Medium High Contrast"
  except Exception:
    pass
  if not a.cpu:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
      try:
        prefs.compute_device_type = dev
        prefs.get_devices()
        if [d for d in prefs.devices if d.type == dev]:
          for d in prefs.devices:
            d.use = d.type == dev
          sc.cycles.device = "GPU"
          print(f"[blender] {dev}")
          break
      except Exception as e:
        print("[blender] no", dev, e)
  world = bpy.data.worlds.new("night")
  sc.world = world
  world.use_nodes = True
  bg = world.node_tree.nodes["Background"]
  bg.inputs["Color"].default_value = (0.006, 0.008, 0.016, 1)
  compositor(sc)

  pitch = bpy.data.objects.new("pitch_frame", None)
  sc.collection.objects.link(pitch)
  pitch.matrix_world = to_sim
  post = principled("post", (0.95, 0.95, 0.95), rough=0.25, coat=0.3)[0]
  netm = net_material()
  goal_net(pitch, netm)
  if a.uefa_cameras:  # their gantries: keep the seats around each camera position empty
    blender_stadium.KEEP_CLEAR = [tuple(json.loads(pp.read_text())["position"])
                                  for pp in Path(a.uefa_cameras).glob("*.cam.json")]
  blender_stadium.build(pitch, post, goal_net, netm, crowd_dir=a.humanoid_crowd)

  mats = {"silver": principled("silver", (0.72, 0.73, 0.75), rough=0.28, metal=0.55)[0],
          "black": principled("black", (0.025, 0.025, 0.03), rough=0.42, coat=0.2)[0],
          "post": post, "ball": ball_material()}
  objs = []
  for g in meta["geoms"]:
    if g["material"] == "net":
      objs.append(None)
      continue
    if g["kind"] == "mesh":
      bpy.ops.wm.obj_import(filepath=str(a.scene / "meshes" / f"{g['mesh']}.obj"), forward_axis="Y", up_axis="Z")
      ob = bpy.context.selected_objects[0]
      ob.data.materials.clear()
      ob.data.materials.append(mats.get(g["material"], mats["silver"]))
      smooth(ob)
    elif g["kind"] == "sphere":
      bpy.ops.mesh.primitive_uv_sphere_add(radius=g["size"][0], segments=48, ring_count=24)
      ob = bpy.context.object
      bpy.ops.object.shade_smooth()
      ob.data.materials.append(mats["ball"])
    elif g["kind"] == "capsule":
      ob = capsule(g["name"], g["size"][0], g["size"][1], mats["post"])
    else:
      objs.append(None)
      continue
    ob.name = g["name"]
    ob.rotation_mode = "QUATERNION"
    objs.append(ob)
  # keyframes: sim frame f -> scene frame f + 1 + K0, linear (slow motion samples sub-frames).
  # With a partner (Carvajal's cross) this rollout starts K0 frames into the scene.
  bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
  # Other robots: --actors json, or the older --partner/--partner-xform (Carvajal's cross)
  if a.actors:
    A = json.loads(a.actors.read_text())
  elif a.partner:
    X = json.loads(a.partner_xform.read_text())
    A = {"kicker_k0": int(X["k0"]), "actors": [{
      "name": "carvajal", "dir": str(a.partner), "R": X["R"], "t": X["t"], "start": 0,
      "ball": [1, int(X["k0"])], "role": "crosser", "strike_frame": int(X["partner_strike_frame"])}]}
  else:
    A = {"kicker_k0": 0, "actors": []}
  K0 = int(A["kicker_k0"])
  for f in range(T):
    for j, ob in enumerate(objs):
      if ob is None or (meta["geoms"][j]["static"] and f > 0):
        continue
      ob.location = pos[f, j].tolist()
      ob.rotation_quaternion = quat[f, j].tolist()
      ob.keyframe_insert("location", frame=f + 1 + K0)
      ob.keyframe_insert("rotation_quaternion", frame=f + 1 + K0)
  if K0:  # kicker (and its ball) hidden until its motion starts; the goal is always there
    for j, ob in enumerate(objs):
      if ob is None or meta["geoms"][j]["static"]:
        continue
      for fr, hide in ((1, True), (K0, True), (K0 + 1, False)):
        ob.hide_render = hide
        ob.keyframe_insert("hide_render", frame=fr)

  def show_window(ob, first, last):
    """hide_render keyframes: visible on scene frames [first, last] only."""
    keys = [(1, first > 1)] + ([(first - 1, True)] if first > 2 else []) + [(first, False), (last, False), (last + 1, True)]
    for fr, hide in keys:
      ob.hide_render = hide
      ob.keyframe_insert("hide_render", frame=max(fr, 1))

  def add_actor(spec):
    """Another robot's exported rollout, mapped into the kicker's frame by R, t. Actor frame f is
    scene frame f + 1 + start; `frames` [a, b] uses only that slice (a == b: one pose held over
    `visible`); `visible` [first, last] scene frames (default: always); `ball` [first, last] scene
    frames its ball is shown (null: never). Returns pelvis and ball tracks in the kicker's frame."""
    from mathutils import Quaternion

    d = Path(spec["dir"])
    pm = json.loads((d / "scene.json").read_text())
    PP = np.load(d / "poses.npz")
    Rm = np.array(spec["R"])
    qR = Matrix(Rm.tolist()).to_quaternion()
    ppos = PP["pos"] @ Rm.T + np.array(spec["t"])
    pq = PP["quat"]
    f0, f1 = spec.get("frames", [0, len(ppos) - 1])
    start = int(spec.get("start", 0))
    vis = spec.get("visible")
    held = f0 == f1
    if held and not vis:
      raise ValueError(f"actor {spec['name']}: a held pose needs a 'visible' window")
    for j, g in enumerate(pm["geoms"]):
      if g["kind"] == "mesh":
        bpy.ops.wm.obj_import(filepath=str(d / "meshes" / f"{g['mesh']}.obj"), forward_axis="Y", up_axis="Z")
        ob = bpy.context.selected_objects[0]
        ob.data.materials.clear()
        ob.data.materials.append(mats.get(spec.get("material", {}).get(g["material"], g["material"]), mats["silver"]))
        smooth(ob)
      elif g["kind"] == "sphere":
        if spec.get("ball") is None:
          continue
        bpy.ops.mesh.primitive_uv_sphere_add(radius=g["size"][0], segments=48, ring_count=24)
        ob = bpy.context.object
        bpy.ops.object.shade_smooth()
        ob.data.materials.append(mats["ball"])
      else:
        continue
      ob.name = f"{spec['name']}_{g['name']}"
      ob.rotation_mode = "QUATERNION"
      frames = [(f0, vis[0]), (f0, vis[1])] if held else [(f, f + 1 + start) for f in range(f0, f1 + 1)]
      for f, fr in frames:
        ob.location = ppos[f, j].tolist()
        ob.rotation_quaternion = tuple(qR @ Quaternion(pq[f, j].tolist()))
        ob.keyframe_insert("location", frame=fr)
        ob.keyframe_insert("rotation_quaternion", frame=fr)
      if g["kind"] == "sphere":
        show_window(ob, *spec["ball"])
      elif vis:
        show_window(ob, *vis)
    print(f"[blender] actor {spec['name']}: frames {f0}-{f1}, start {start}, visible {vis}, ball {spec.get('ball')}")
    pel = ppos[:, pm["pelvis_geom"]]
    return pel, (ppos[:, pm["ball_geom"]] if pm.get("ball_geom") is not None else pel)

  tracks = {}
  for spec in A["actors"]:
    tracks[spec.get("role") or spec["name"]] = (spec, *add_actor(spec))
  cr = tracks.get("crosser")
  partner_pel, partner_ball = (cr[1], cr[2]) if cr else (None, None)
  for ob in objs:
    if ob is not None and ob.animation_data and ob.animation_data.action:
      for fc in getattr(ob.animation_data.action, "fcurves", []):
        for k in fc.keyframe_points:
          k.interpolation = "LINEAR"

  if a.ovation is not None:  # replays rewind to before the goal, so the crowd is seated in them
    blender_stadium.applause(goal_f + 1 + K0 + int(a.ovation * FPS), FPS)
  cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
  sc.collection.objects.link(cam)
  sc.camera = cam
  cam.data.sensor_width = 36
  cam.data.dof.use_dof = True

  # ---------------------------------------------------------------- shots (pitch frame)
  sp = S2P(pelvis[strike])  # strike position in the pitch frame (~ penalty spot)
  pel_p = np.array([S2P(p) for p in pelvis])
  ball_p = np.array([S2P(p) for p in ball])

  def track(w_ball):
    """Per-sim-frame target in the pitch frame: robot (chest height) blended toward the ball."""
    body = pel_p.copy()
    body[:, 2] = np.clip(body[:, 2] + 0.2, 0.8, None)
    w = np.array([w_ball(f) for f in range(T)])[:, None]
    return (1 - w) * body + w * ball_p

  def ramp(f, f0, f1):
    return ease((f - f0) / max(f1 - f0, 1))

  live_t = damped(track(lambda f: 0.25 + 0.5 * ramp(f, strike, goal_f)), 12)
  side_t = damped(track(lambda f: 0.15 * ramp(f, strike - 4, strike + 6)), 5)
  behind_t = damped(track(lambda f: 0.6 * ramp(f, strike + 8, goal_f - 6)), 8)
  shots = [
    # name, sim start, sim end, slow-motion factor, camera(pos fn, target fn, lens fn, fstop)
    ("live", 0, min(T - 1, goal_f + 30), 1.0,
     lambda s: (-48.0, -34 - 22.0, 19.0), lambda s: live_t[int(s)], lambda s: 70.0, 11.0),
    ("replay_side", max(0, strike - 22), strike + 14, 4.0,
     lambda s: (sp[0] - 2.0, sp[1] - 25.0, 1.3), lambda s: side_t[int(s)], lambda s: 180.0, 1.4),
    # in-goal "net cam": inside the goal at grass level, the ball flies straight at the lens
    ("replay_netcam", strike - 10, min(T - 1, goal_f + 10), 2.0,
     lambda s: (1.6, 0.9, 0.35), lambda s: behind_t[int(s)], lambda s: 24.0, 2.8),
    ("replay_reverse", strike, min(T - 1, goal_f + 40), 1.5,
     lambda s: (sp[0] - 6.0, sp[1] - 1.6, 1.6), lambda s: (0.0, 0.0, 0.7), lambda s: 40.0, 6.0),
  ]
  # celebration (long rollouts): live steadicam from the get-up through Ronaldo's run, then a slow
  # push-in on the hands-on-hips stance
  if T > goal_f + 400:
    zs = pel_p[:, 2]
    getup = int(next(f for f in range(goal_f + 50, T) if zs[f] > 0.4))
    sp_xy = np.linalg.norm(np.diff(pel_p[:, :2], axis=0), axis=1) / dt
    sp_xy = np.convolve(sp_xy, np.ones(25) / 25, mode="same")  # ignore balance sway
    tail_max = np.maximum.accumulate(sp_xy[::-1])[::-1]  # max speed from each frame to the end
    still = np.nonzero(tail_max < 0.25)[0]  # standing balance sway stays below ~0.2 m/s
    stance = int(still[0]) if len(still) else T - 1
    pel_s = damped(pel_p, 10)
    run = pel_p[stance, :2] - pel_p[min(getup + 150, stance - 1), :2]
    run_dir = run / max(np.linalg.norm(run), 1e-6)
    perp = np.array([run_dir[1], -run_dir[0]])
    if (pel_p[stance, :2] + 8.5 * perp)[0] > pel_p[stance, 0]:
      perp = -perp  # keep the follow camera on the field side (it drifted into the goal net)
    end = pel_p[stance]
    print(f"[blender] celebration: get-up frame {getup}, stance from frame {stance}, run dir {np.round(run_dir, 2)}")
    shots += [
      ("celebration", max(goal_f + 40, getup - 50), stance + 25, 1.0,
       lambda s: (*(pel_s[int(s), :2] + 8.5 * perp - 1.5 * run_dir), 1.8),
       lambda s: (*pel_s[int(s), :2], pel_s[int(s), 2] + 0.25), lambda s: 55.0, 2.8),
      ("stance", stance - 25, min(T - 1, stance + 225), 1.0,
       lambda s: (*(end[:2] + 4.2 * run_dir), 1.25), lambda s: (end[0], end[1], end[2] + 0.35),
       lambda s: 35.0 + 25.0 * ramp(s, stance - 25, stance + 225), 2.0),
    ]
  if cr:
    # opening shot: behind Carvajal's shoulder, pans from him onto the ball flying into the box;
    # times in kicker frames (negative = before Ronaldo's run-up), ends where "live" begins
    c0 = int(cr[0].get("start", 0))  # Carvajal's frame 0 = scene frame c0 + 1
    ps = int(cr[0]["strike_frame"]) + c0  # scene frame - 1 of his strike
    cpel_a = np.array([S2P(p) for p in partner_pel])
    cbal_a = np.array([S2P(p) for p in partner_ball])
    Tp = len(cpel_a)
    cpel = np.array([cpel_a[int(np.clip(g - c0, 0, Tp - 1))] for g in range(c0 + Tp)])  # scene-indexed
    cbal = np.array([cbal_a[int(np.clip(g - c0, 0, Tp - 1))] for g in range(c0 + Tp)])
    to_k = sp[:2] - cpel[ps, :2]
    to_k /= np.linalg.norm(to_k)
    side = np.array([-to_k[1], to_k[0]])
    if (cpel[ps, :2] + 4.0 * side)[1] > cpel[ps, 1] and abs(cpel[ps, 1]) > 30:
      side = -side
    cam_xy = cpel[ps, :2] - 5.5 * to_k + 3.0 * side
    Tc = len(cpel)
    ctr = np.zeros((Tc + K0 + 40, 3))
    for g in range(len(ctr)):
      body = cpel[min(g, Tc - 1)].copy()
      body[2] = max(body[2] + 0.2, 0.8)
      if g < K0:
        bpos = cbal[min(g, Tc - 1)]
      else:
        bpos = ball_p[min(g - K0, T - 1)]
      w = ramp(g, ps - 2, ps + 25)
      ctr[g] = (1 - w) * body + w * bpos
    ctr = damped(ctr, 6)
    shots.insert(0, ("cross", max(c0, ps - 110) - K0, 0, 1.0,
                     lambda s: (*cam_xy, 1.8), lambda s: ctr[int(s) + K0],
                     lambda s: 45.0 - 10.0 * ramp(s + K0, ps, K0), 3.5))
  def owner_ball(g):
    """Ball in the pitch frame at scene frame g + 1 from the actor that owns it then (None: kicker)."""
    for spec, pel_a, ball_a in tracks.values():
      b = spec.get("ball")
      if b and b[0] <= g + 1 <= b[1]:
        k = int(np.clip(g - int(spec.get("start", 0)), 0, len(ball_a) - 1))
        return S2P(ball_a[k])
    return ball_p[int(np.clip(g - K0, 0, T - 1))]

  if "keeper" in tracks and "passer" in tracks:
    # the build-up (Ronaldo's cut-back -> Vazquez's shot -> Buffon's save), times in scene frames - 1
    pss, kps = tracks["passer"][0], tracks["keeper"][0]
    b0 = int(pss.get("start", 0)) + int(pss["strike_frame"]) - 60
    save = int(kps.get("start", 0)) + int(kps["save_frame"])
    b1 = save + 70
    if A.get("continuous") and "crosser" in tracks:  # one take: follow the parry out to Carvajal
      crs = tracks["crosser"][0]
      b1 = int(crs.get("start", 0)) + int(crs["strike_frame"]) - 110  # where the cross shot starts
    bt = damped(np.array([owner_ball(g) for g in range(b1 + 1)]), 10)
    bt[:, 2] = np.clip(bt[:, 2], 0.6, None)
    sh = tracks["shooter"][0]
    s_strike = int(sh.get("start", 0)) + int(sh["strike_frame"])
    rt = damped(np.array([0.5 * owner_ball(g) + 0.5 * S2P(tracks["keeper"][1][int(np.clip(g - int(kps.get("start", 0)), 0, len(tracks["keeper"][1]) - 1))])
                          for g in range(b1 + 1)]), 6)
    bu = [
      ("buildup", b0 - K0, b1 - K0, 1.0,
       lambda s: (-46.0, -58.0, 21.0), lambda s: bt[int(s) + K0], lambda s: 115.0, 11.0),
      ("buildup_replay", s_strike - 35 - K0, save + 45 - K0, 1.5,
       lambda s: (8.5, 0.0, 6.5), lambda s: rt[int(s) + K0], lambda s: 42.0, 5.6),  # high, over the net
    ]
    if A.get("continuous"):  # live take first; the save's replay after the goal replays
      shots[0:0] = bu[:1]
      after = next((i for i, x in enumerate(shots) if x[0] == "replay_reverse"), len(shots) - 1) + 1
      shots.insert(after, bu[1])
    else:
      shots[0:0] = bu
  if "zidane" in tracks:
    zs, zp = tracks["zidane"][0], tracks["zidane"][1]
    z0 = int(zs.get("start", 0))
    zpos = S2P(zp[0])
    toward = np.array([0.0, 1.0 if zpos[1] < 0 else -1.0])  # from the touchline into the pitch
    shots.append(("zidane", z0 + 20 - K0, min(z0 + len(zp) - 30, z0 + 380) - K0, 1.0,
                  lambda s: (zpos[0] + 1.5, zpos[1] + 9.0 * toward[1], 1.55),
                  lambda s: (zpos[0], zpos[1], 1.05), lambda s: 70.0, 2.8))
  if a.ovation is not None:
    # the Juventus fans stand and applaud: telephoto from the pitch onto the main stand
    g0 = goal_f + int(a.ovation * FPS) + 25
    shots.append(("ovation", g0, min(T - 1, g0 + 175), 1.0,
                  lambda s: (-38.0, -24.0, 1.4), lambda s: (-46.0 + 0.004 * (s - g0), -52.0, 7.5),
                  lambda s: 85.0, 5.6))
  def uefa_edit(old):
    """UEFA's camera positions (tools/calibrate_shot.py, data/cameras/*.cam.json; pitch frame) and
    zooms, each panning to follow the action like the broadcast operators; edited like the
    all-angles video: live take, celebration, replays from 4 angles + net cam, fans, Zidane."""
    cams = {pp.stem.replace(".cam", ""): json.loads(pp.read_text()) for pp in Path(a.uefa_cameras).glob("*.cam.json")}
    by = {x[0]: x for x in old}
    ball_scene = lambda g: owner_ball(g) if "keeper" in tracks else ball_p[int(np.clip(g - K0, 0, T - 1))]
    G = max(goal_f + 120 + K0, 1)
    btrack = damped(np.array([ball_scene(g) for g in range(G + 400)]), 8)
    btrack[:, 2] = np.clip(btrack[:, 2], 0.7, None)

    def follow(cam, s0, s1, slow, lens=None, fstop=8.0, name=None, tgt=None):
        c = cams[cam]
        L = lens or c["lens_mm"]
        tg = tgt or (lambda s: btrack[int(np.clip(s + K0, 0, len(btrack) - 1))])
        return (name or cam, s0, s1, slow, lambda s: tuple(c["position"]), tg, lambda s: L, fstop)

    out = []
    pss = tracks.get("passer")
    start = (int(pss[0].get("start", 0)) + int(pss[0]["strike_frame"]) - 60 - K0) if pss else -40
    # Robots switch where the wide cameras would show it: Buffon (lying after his dive -> standing
    # in goal) at Carvajal's strike, the kicking Ronaldo appearing at his run-up (kicker frame 0).
    # The live wide take ends before the first; close-ups carry the cross and the kick.
    swap = min([int(sp_["visible"][1]) for sp_, _, _ in tracks.values()
                if sp_.get("visible") and sp_["visible"][1] < K0 + T and sp_.get("role") == "keeper"] or [K0 + 1])
    live_end = min(goal_f + 60, swap - 1 - K0)  # the switch happens on this cut
    out.append(follow("main_live", start, live_end, 1.0, lens=105.0, fstop=11.0, name="live"))
    if "cross" in by and live_end < 0:  # over Carvajal's shoulder until the kicker appears
      out.append(("cross_close", live_end, 0, 1.0) + tuple(by["cross"][4:]))
    if live_end < goal_f:  # Cristiano's overhead kick in close-up, real speed, into the net
      kt = damped(track(lambda f: 0.12 * ramp(f, strike - 4, strike + 6) + 0.55 * ramp(f, strike + 6, goal_f)), 5)
      out.append(("kick_close", max(live_end, 0), goal_f + 45, 1.0,
                  lambda s: (sp[0] - 3.0, sp[1] - 13.0, 1.35), lambda s: kt[int(np.clip(s, 0, T - 1))],
                  lambda s: 62.0 + 18.0 * ramp(s, strike - 30, strike), 2.8))
    out += [by[n] for n in ("celebration", "stance") if n in by]
    if "keeper" in tracks:
        kps, sh = tracks["keeper"][0], tracks["shooter"][0]
        save = int(kps.get("start", 0)) + int(kps["save_frame"]) - K0
        s_str = int(sh.get("start", 0)) + int(sh["strike_frame"]) - K0
        out.append(follow("behind_goal", s_str - 30, save + 60, 1.0, name="replay_behind_goal"))
        out.append(follow("high_near", save - 20, min(goal_f + 20, swap - 1 - K0), 1.0, name="replay_high"))
    out.append(follow("side_high", strike - 25, strike + 30, 3.0, fstop=4.0, name="replay_side_high"))
    if "replay_side" in by:  # the low pitch-side close-up of the kick, 4x slow
      out.append(by["replay_side"])
    out.append(follow("reverse_tele", strike - 5, goal_f + 40, 1.5, fstop=5.6, name="replay_reverse_tele"))
    out += [by[n] for n in ("replay_netcam", "ovation", "zidane") if n in by]
    return out

  if a.uefa_cameras:
    shots = uefa_edit(shots)
  if a.only:
    keep = set(a.only.split(","))
    shots = [x for x in shots if x[0] in keep]

  a.out.mkdir(parents=True, exist_ok=True)
  sc.render.image_settings.file_format = "PNG"
  n, cuts = 0, []
  for name, s0, s1, slow, cpos, ctgt, clens, fstop in shots:
    times = np.arange(s0, s1, 1.0 / slow)
    if name == "replay_reverse":  # hold on the ball in the net
      times = np.concatenate([times, np.full(int(0.6 * FPS), times[-1])])
    if a.preview:
      times = times[[int(0.62 * (len(times) - 1))]]
    cuts.append({"shot": name, "first_frame": n + 1, "frames": len(times), "slowmo": slow})
    for s in times:
      fi = int(math.floor(s))
      sc.frame_set(fi + 1 + K0, subframe=float(s - fi))
      loc = P2S(cpos(s))
      tgt = P2S(ctgt(s))
      look_at(cam, loc, tgt)
      cam.data.lens = clens(s)
      cam.data.dof.aperture_fstop = fstop
      cam.data.dof.focus_distance = float(np.linalg.norm(tgt - loc))
      sc.render.motion_blur_shutter = 0.5 / slow
      n += 1
      sc.render.filepath = str(a.out / (f"{name}_{n:04d}.png" if a.preview else f"frame_{n:04d}.png"))
      if a.skip_existing and Path(sc.render.filepath).exists():
        continue
      bpy.ops.render.render(write_still=True)
    print(f"[blender] shot {name}: {len(times)} frames")
  (a.out / "shots.json").write_text(json.dumps(cuts, indent=1))
  if a.preview:
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out / "scene.blend"))
  print("[blender] done ->", a.out)


main()
