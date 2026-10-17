"""Photoreal Cycles render of a dumped rollout: G1 meshes, ball and goal on a football pitch.

  # 1. states:  eval_render_local.py ... --dump-states --no-video --output-dir outputs/eval/<run>
  # 2. scene:   third_party/mjlab/.venv/bin/python tools/export_blender_scene.py outputs/eval/<run>
  # 3. render (GPU node; see slurm/blender_render.sbatch):
  blender -b --factory-startup -P tools/blender_render.py -- \
      --scene outputs/eval/<run>/blender --out outputs/blender/<name> [--frames 0:140] [--still 60]

The pitch, lines and net are built here in the goal's frame (x = into the goal, goal line at x = 0,
so the strike point 11 m out sits on the penalty spot); robot, ball and goal posts come from the
simulation. The camera is a panning broadcast camera: tight on the robot for the kick, then it
follows the ball and widens until the ball is in the net.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


def args():
  ap = argparse.ArgumentParser()
  ap.add_argument("--scene", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--frames", default=None, help="sim frames a:b (default: start .. ball in net + 0.6 s)")
  ap.add_argument("--still", type=int, default=None, help="render only this sim frame (look-dev)")
  ap.add_argument("--samples", type=int, default=96)
  ap.add_argument("--res", default="1280x720")
  ap.add_argument("--slowmo", type=float, default=2.0, help="playback slow-down (sim 50 Hz -> video fps)")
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


def grass_material():
  m, b = principled("grass", (0.1, 0.3, 0.07), rough=0.85)
  nt = m.node_tree
  L = nt.links
  tc = node(nt, "ShaderNodeTexCoord")
  # mowing stripes parallel to the goal line: 5.5 m bands along pitch x (object coords)
  sep = node(nt, "ShaderNodeSeparateXYZ")
  L.new(tc.outputs["Object"], sep.inputs[0])
  div = node(nt, "ShaderNodeMath", _operation="DIVIDE")
  div.inputs[1].default_value = 5.5
  L.new(sep.outputs["X"], div.inputs[0])
  flo = node(nt, "ShaderNodeMath", _operation="FLOOR")
  L.new(div.outputs[0], flo.inputs[0])
  mod = node(nt, "ShaderNodeMath", _operation="FLOORED_MODULO")
  mod.inputs[1].default_value = 2.0
  L.new(flo.outputs[0], mod.inputs[0])
  noise = node(nt, "ShaderNodeTexNoise", Scale=0.6, Detail=6.0)
  L.new(tc.outputs["Object"], noise.inputs["Vector"])
  mix = node(nt, "ShaderNodeMix", _data_type="RGBA")
  mix.inputs["A"].default_value = (0.045, 0.17, 0.03, 1)
  mix.inputs["B"].default_value = (0.06, 0.21, 0.035, 1)
  L.new(mod.outputs[0], mix.inputs["Factor"])
  mix2 = node(nt, "ShaderNodeMix", _data_type="RGBA", _blend_type="MULTIPLY")
  mix2.inputs["Factor"].default_value = 0.25
  L.new(mix.outputs["Result"], mix2.inputs["A"])
  L.new(noise.outputs["Color"], mix2.inputs["B"])
  L.new(mix2.outputs["Result"], b.inputs["Base Color"])
  fine = node(nt, "ShaderNodeTexNoise", Scale=400.0, Detail=2.0)
  L.new(tc.outputs["Object"], fine.inputs["Vector"])
  bump = node(nt, "ShaderNodeBump", Strength=0.35, Distance=0.02)
  L.new(fine.outputs["Fac"], bump.inputs["Height"])
  L.new(bump.outputs["Normal"], b.inputs["Normal"])
  b.inputs["Specular IOR Level"].default_value = 0.25
  return m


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


def strip(p0, p1, w):
  """Quad (4 verts) for a line from p0 to p1 of width w on the ground (pitch frame)."""
  p0, p1 = np.array(p0, float), np.array(p1, float)
  d = (p1 - p0) / np.linalg.norm(p1 - p0)
  n = np.array([-d[1], d[0]]) * w / 2
  return [(*(p0 + n), 0), (*(p1 + n), 0), (*(p1 - n), 0), (*(p0 - n), 0)]


def pitch_lines(parent, mat):
  """Penalty-area markings (IFAB): goal line x = 0, field toward -x."""
  w, z = 0.12, 0.004
  segs = [((0, -34), (0, 34)),
          ((0, -9.16), (-5.5, -9.16)), ((-5.5, -9.16), (-5.5, 9.16)), ((-5.5, 9.16), (0, 9.16)),
          ((0, -20.16), (-16.5, -20.16)), ((-16.5, -20.16), (-16.5, 20.16)), ((-16.5, 20.16), (0, 20.16))]
  verts, faces = [], []
  for a, b in segs:
    q = strip(a, b, w)
    faces.append([len(verts) + i for i in range(4)])
    verts += q
  # penalty arc (radius 9.15 around the spot, outside the box) + spot
  a0 = math.acos(5.5 / 9.15)
  angs = np.linspace(math.pi - a0, math.pi + a0, 40)
  for r_in, r_out, (cx, cy), angles in ((9.15 - w / 2, 9.15 + w / 2, (-11, 0), angs),
                                        (0, 0.11, (-11, 0), np.linspace(0, 2 * math.pi, 25))):
    for t0, t1 in zip(angles[:-1], angles[1:]):
      q = [(cx + r_out * math.cos(t0), cy + r_out * math.sin(t0), 0), (cx + r_out * math.cos(t1), cy + r_out * math.sin(t1), 0),
           (cx + r_in * math.cos(t1), cy + r_in * math.sin(t1), 0), (cx + r_in * math.cos(t0), cy + r_in * math.sin(t0), 0)]
      faces.append([len(verts) + i for i in range(4)])
      verts += q
  ob = mesh_obj("lines", verts, faces, mat=mat, parent=parent)
  ob.location.z = z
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


def crowd_material():
  """Seen from the pitch a crowd is a speckle of shirts and faces: tiny Voronoi cells, random
  colours, darkened, with a faint glow so the stands read in the dark."""
  m, b = principled("crowd", (0.1, 0.1, 0.1), rough=0.9)
  nt = m.node_tree
  L = nt.links
  tc = node(nt, "ShaderNodeTexCoord")
  vor = node(nt, "ShaderNodeTexVoronoi", Scale=9.0)
  L.new(tc.outputs["Object"], vor.inputs["Vector"])
  hsv = node(nt, "ShaderNodeHueSaturation", Saturation=0.7, Value=0.16)
  L.new(vor.outputs["Color"], hsv.inputs["Color"])
  # seating tiers: darker band every 0.85 m of height
  sep = node(nt, "ShaderNodeSeparateXYZ")
  L.new(tc.outputs["Object"], sep.inputs[0])
  tier = node(nt, "ShaderNodeTexWave", _wave_type="BANDS", _bands_direction="Z", Scale=0.0, Distortion=0.0)
  wave_in = node(nt, "ShaderNodeCombineXYZ")
  L.new(sep.outputs["Z"], wave_in.inputs["Z"])
  sc_ = node(nt, "ShaderNodeVectorMath", _operation="SCALE")
  sc_.inputs["Scale"].default_value = 1.0 / 0.85 / 6.0
  L.new(wave_in.outputs[0], sc_.inputs[0])
  L.new(sc_.outputs[0], tier.inputs["Vector"])
  tier.inputs["Scale"].default_value = 1.0
  shade = node(nt, "ShaderNodeMix", _data_type="RGBA", _blend_type="MULTIPLY")
  shade.inputs["Factor"].default_value = 0.25
  L.new(hsv.outputs["Color"], shade.inputs["A"])
  L.new(tier.outputs["Color"], shade.inputs["B"])
  hsv = shade
  L.new(shade.outputs["Result"], b.inputs["Base Color"])
  L.new(hsv.outputs["Result"], b.inputs["Emission Color"])
  b.inputs["Emission Strength"].default_value = 0.04
  return m


def ellipse_ring(name, cx, rx0, ry0, z0, rx1, ry1, z1, mat, parent, n=160):
  verts, faces = [], []
  for i in range(n):
    t = 2 * math.pi * i / n
    verts += [(cx + rx0 * math.cos(t), ry0 * math.sin(t), z0), (cx + rx1 * math.cos(t), ry1 * math.sin(t), z1)]
  for i in range(n):
    j = (i + 1) % n
    faces.append([2 * i, 2 * j, 2 * j + 1, 2 * i + 1])
  return mesh_obj(name, verts, faces, mat=mat, parent=parent)


def stadium(parent, half_len=52.5, half_wid=34.0):
  """Pitch centre at x = -half_len in the goal frame. Stands as an elliptical bowl, LED boards,
  roof edge, and four floodlight banks aimed at this penalty area."""
  cx = -half_len
  ellipse_ring("stands", cx, half_len + 14, half_wid + 10, 1.2, half_len + 55, half_wid + 48, 30.0, crowd_material(), parent)
  ellipse_ring("stands_wall", cx, half_len + 14, half_wid + 10, 0.0, half_len + 14, half_wid + 10, 1.2,
               principled("wall", (0.05, 0.06, 0.08), rough=0.6)[0], parent)
  roof, _ = principled("roof", (0.03, 0.03, 0.035), rough=0.5)
  ellipse_ring("roof", cx, half_len + 52, half_wid + 45, 30.0, half_len + 42, half_wid + 33, 34.0, roof, parent)
  # LED advertising boards, 4 m behind the goal line and along the touchlines
  led = bpy.data.materials.new("led")
  led.use_nodes = True
  bl = led.node_tree.nodes["Principled BSDF"]
  nt = led.node_tree
  tc = node(nt, "ShaderNodeTexCoord")
  wave = node(nt, "ShaderNodeTexWave", Scale=0.25, Distortion=0.0)
  nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
  ramp = nt.nodes.new("ShaderNodeValToRGB")
  ramp.color_ramp.interpolation = "CONSTANT"
  ramp.color_ramp.elements[0].color = (0.01, 0.03, 0.18, 1)
  ramp.color_ramp.elements[1].position = 0.8
  ramp.color_ramp.elements[1].color = (0.25, 0.55, 0.9, 1)
  nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
  nt.links.new(ramp.outputs["Color"], bl.inputs["Base Color"])
  nt.links.new(ramp.outputs["Color"], bl.inputs["Emission Color"])
  bl.inputs["Emission Strength"].default_value = 0.8
  boards = [((4.0, -30.0), (4.0, 30.0)), ((0.0, -half_wid - 4), (-2 * half_len, -half_wid - 4)),
            ((0.0, half_wid + 4), (-2 * half_len, half_wid + 4))]
  verts, faces = [], []
  for (x0, y0), (x1, y1) in boards:
    k = len(verts)
    verts += [(x0, y0, 0), (x1, y1, 0), (x1, y1, 0.9), (x0, y0, 0.9)]
    faces.append([k, k + 1, k + 2, k + 3])
  mesh_obj("boards", verts, faces, mat=led, parent=parent)
  # even floodlit pitch: a big overhead panel, invisible to the camera (floodlights below give shadows)
  fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "AREA"))
  fill.data.shape = "RECTANGLE"
  fill.data.size, fill.data.size_y = 2 * half_len, 2 * half_wid
  fill.data.energy = 1.2e4
  fill.visible_camera = False
  bpy.context.scene.collection.objects.link(fill)
  fill.parent = parent
  fill.location = (cx, 0.0, 45.0)
  # floodlights on the roof edge, aimed at the penalty area
  aim = Vector((-11.0, 0.0, 0.0))
  for i, (lx, ly) in enumerate(((cx + 50, -half_wid - 40), (cx + 50, half_wid + 40),
                                (cx - 10, -half_wid - 42), (cx - 10, half_wid + 42))):
    light = bpy.data.objects.new(f"flood{i}", bpy.data.lights.new(f"flood{i}", "AREA"))
    light.data.shape = "RECTANGLE"
    light.data.size, light.data.size_y = 14.0, 3.0
    light.data.energy = 2.2e5
    light.data.color = (1.0, 0.97, 0.92)
    bpy.context.scene.collection.objects.link(light)
    light.parent = parent
    light.location = (lx, ly, 34.0)
    light.rotation_euler = (Vector((lx, ly, 34.0)) - aim).to_track_quat("Z", "Y").to_euler()
    strip_ob = mesh_obj(f"flood_panel{i}", [(-7, -1.5, 0), (7, -1.5, 0), (7, 1.5, 0), (-7, 1.5, 0)], [[0, 1, 2, 3]])
    strip_ob.parent = light
    glow = bpy.data.materials.new(f"glow{i}")
    glow.use_nodes = True
    gb = glow.node_tree.nodes["Principled BSDF"]
    gb.inputs["Emission Color"].default_value = (1, 0.97, 0.92, 1)
    gb.inputs["Emission Strength"].default_value = 40.0
    strip_ob.data.materials.append(glow)
    strip_ob.visible_shadow = False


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

  # key moments: strike = first jump (> 4 m/s) of ball velocity toward the goal; goal = ball over the line
  bv = np.diff(ball, axis=0) / dt
  jump = np.diff(bv, axis=0)[:, :2] @ gd[:2]
  strike = int(np.nonzero(jump > 4.0)[0][0]) + 1
  past = (ball[:, :2] - gc[:2]) @ gd[:2]
  crossed = np.nonzero(past > 0.11)[0]
  goal_f = int(crossed[crossed > strike][0]) if len(crossed[crossed > strike]) else min(T - 1, strike + 50)
  f0, f1 = 0, min(T - 1, goal_f + int(0.6 / dt))
  if a.frames:
    f0, f1 = (int(x) for x in a.frames.split(":"))
  print(f"[blender] frames {T}, strike {strike}, ball over the line {goal_f}, render {f0}:{f1}")

  bpy.ops.wm.read_factory_settings(use_empty=True)
  sc = bpy.context.scene
  sc.render.engine = "CYCLES"
  rx, ry = (int(v) for v in a.res.split("x"))
  sc.render.resolution_x, sc.render.resolution_y = rx, ry
  sc.render.fps = max(1, round(1 / dt / a.slowmo))
  sc.cycles.samples = a.samples
  sc.cycles.use_denoising = True
  sc.cycles.max_bounces = 6
  sc.render.use_motion_blur = True
  sc.render.motion_blur_shutter = 0.25
  try:
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
  except Exception as e:
    print("[blender] color management:", e)
  if not a.cpu:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
      try:
        prefs.compute_device_type = dev
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == dev]
        if gpus:
          for d in prefs.devices:
            d.use = d.type == dev
          sc.cycles.device = "GPU"
          print(f"[blender] {dev}: {[d.name for d in gpus]}")
          break
      except Exception as e:
        print("[blender] no", dev, e)

  # night match (the real one kicked off 20:45 in Turin): dark sky, floodlights, stands
  world = bpy.data.worlds.new("night")
  sc.world = world
  world.use_nodes = True
  world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.012, 1)
  world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0

  # pitch frame: origin at the goal centre, +x into the goal
  pitch = bpy.data.objects.new("pitch_frame", None)
  sc.collection.objects.link(pitch)
  R = Matrix(((gd[0], lat[0], 0), (gd[1], lat[1], 0), (0, 0, 1)))
  pitch.matrix_world = Matrix.Translation(Vector((gc[0], gc[1], 0))) @ R.to_4x4()
  grass = grass_material()
  mesh_obj("grass", [(-60, -45, 0), (25, -45, 0), (25, 45, 0), (-60, 45, 0)], [[0, 1, 2, 3]], mat=grass, parent=pitch)
  white, _ = principled("line", (0.92, 0.92, 0.9), rough=0.7)
  pitch_lines(pitch, white)
  goal_net(pitch, net_material())
  stadium(pitch)

  # simulated objects
  mats = {"silver": principled("silver", (0.72, 0.73, 0.75), rough=0.28, metal=0.55)[0],
          "black": principled("black", (0.025, 0.025, 0.03), rough=0.42, coat=0.2)[0],
          "post": principled("post", (0.95, 0.95, 0.95), rough=0.25, coat=0.3)[0],
          "ball": ball_material()}
  objs = []
  for j, g in enumerate(meta["geoms"]):
    if g["material"] == "net":
      objs.append(None)  # nets are built above as real netting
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

  for f in range(f0, f1 + 1):
    for j, ob in enumerate(objs):
      if ob is None or (meta["geoms"][j]["static"] and f > f0):
        continue
      ob.location = pos[f, j].tolist()
      ob.rotation_quaternion = quat[f, j].tolist()
      ob.keyframe_insert("location", frame=f - f0 + 1)
      ob.keyframe_insert("rotation_quaternion", frame=f - f0 + 1)

  # two shots with a cut, like a broadcast replay:
  #   1. side close-up (long lens, pans with the robot) through the strike
  #   2. reverse angle from in front of the kicker toward the goal: robot lands in the
  #      foreground, ball flies into the net
  def camera(name, lens, fstop, focus):
    c = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    sc.collection.objects.link(c)
    c.data.sensor_width = 36
    c.data.lens = lens
    c.data.dof.use_dof = True
    c.data.dof.aperture_fstop = fstop
    t = bpy.data.objects.new(name + "_target", None)
    sc.collection.objects.link(t)
    tc = c.constraints.new("TRACK_TO")
    tc.target, tc.track_axis, tc.up_axis = t, "TRACK_NEGATIVE_Z", "UP_Y"
    c.data.dof.focus_object = focus or t
    return c, t

  strike_xy = pelvis[strike, :2]
  cut = strike + 8
  cam1, t1 = camera("cam_side", 100, 2.8, None)
  cam1.location = (*(strike_xy + 13.0 * lat[:2]), 2.4)
  body = smooth_track(pelvis.copy(), 6)
  body[:, 2] = np.clip(body[:, 2] + 0.15, 0.7, None)
  for f in range(f0, min(cut, f1) + 1):
    t1.location = body[f].tolist()
    t1.keyframe_insert("location", frame=f - f0 + 1)

  cam2, t2 = camera("cam_reverse", 32, 6.0, None)
  away = strike_xy - 7.5 * gd[:2] + 2.2 * lat[:2]  # in front of the kicker, slightly off-axis
  cam2.location = (*away, 1.7)
  t2.location = (*(gc[:2] - 0.5 * gd[:2] + 0.25 * (strike_xy - gc[:2]) * 0), 1.1)
  cam2.data.dof.focus_distance = float(np.linalg.norm(away - strike_xy)) + 2.0
  cam2.data.dof.focus_object = None

  sc.camera = cam1
  m1 = sc.timeline_markers.new("side", frame=1)
  m1.camera = cam1
  m2 = sc.timeline_markers.new("reverse", frame=cut - f0 + 1)
  m2.camera = cam2

  sc.frame_start, sc.frame_end = 1, f1 - f0 + 1
  a.out.mkdir(parents=True, exist_ok=True)
  sc.render.image_settings.file_format = "PNG"
  if a.still is not None:
    sc.frame_set(a.still - f0 + 1)
    sc.camera = cam1 if a.still < cut else cam2
    sc.render.filepath = str(a.out / f"still_{a.still:04d}.png")
    bpy.ops.render.render(write_still=True)
  else:
    sc.render.filepath = str(a.out / "frame_")
    bpy.ops.render.render(animation=True)
  bpy.ops.wm.save_as_mainfile(filepath=str(a.out / "scene.blend"))
  print("[blender] done ->", a.out)


main()
