"""Procedural night-match football stadium for tools/blender_render.py (Blender 5.1, Cycles).

Everything is built in the *pitch frame* of the goal the kick is aimed at: goal line at x = 0,
the field toward -x (far goal line at x = -105), touchlines at y = +-34. The caller parents the
returned root to an empty that maps this frame onto the simulation's coordinates.

  pitch:   striped grass (stripes parallel to the goal lines), full IFAB markings, run-off,
           far goal with netting, corner flags
  stands:  four two-tier stands of stepped concrete with ~30k instanced spectators (seated,
           standing, arms up) in random clothing, stewards in high-vis along the front, LED
           ribbon between the tiers, cantilever roofs with a row of floodlights on the front
           edge, closed corners with a big screen
  boards:  LED perimeter boards with text
  ovation: applause(frame) - from that frame the seated/standing spectators stand and clap
           (three groups out of phase); the arms-up ones keep cheering
  light:   area lights along every roof edge aimed at the pitch, weak overhead fill
"""

import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector

L, W = 105.0, 68.0  # pitch length / width
HL, HW = L / 2, W / 2
CROWD = []  # (host, seat points, stand root, person mesh) of seated/standing spectators, for applause()
CLAP = None  # humanoid crowd: the G1 clapping mesh (shape key "apart"); None -> box people
KEEP_CLEAR = []  # pitch-frame points (broadcast camera positions) with no spectators within KEEP_CLEAR_R
KEEP_CLEAR_R = 4.0


# ------------------------------------------------------------------------------------- helpers
def node(nt, kind, **inputs):
  n = nt.nodes.new(kind)
  for k, v in inputs.items():
    if k.startswith("_"):
      setattr(n, k[1:], v)
    else:
      n.inputs[k].default_value = v
  return n


def mat_principled(name, color, rough=0.5, metal=0.0, emit=None, strength=0.0):
  m = bpy.data.materials.new(name)
  m.use_nodes = True
  b = m.node_tree.nodes["Principled BSDF"]
  b.inputs["Base Color"].default_value = (*color, 1)
  b.inputs["Roughness"].default_value = rough
  b.inputs["Metallic"].default_value = metal
  if emit is not None:
    b.inputs["Emission Color"].default_value = (*emit, 1)
    b.inputs["Emission Strength"].default_value = strength
  return m


def link(ob, parent):
  bpy.context.scene.collection.objects.link(ob)
  ob.parent = parent
  return ob


def mesh(name, verts, faces, parent, mat=None, uvs=None):
  me = bpy.data.meshes.new(name)
  me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(f) for f in faces])
  if uvs is not None:
    layer = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
      for li in poly.loop_indices:
        layer.data[li].uv = uvs[me.loops[li].vertex_index]
  me.update()
  ob = link(bpy.data.objects.new(name, me), parent)
  if mat is not None:
    me.materials.append(mat)
  return ob


def empty(name, parent, loc=(0, 0, 0), rot_z=0.0):
  e = link(bpy.data.objects.new(name, None), parent)
  e.location = loc
  e.rotation_euler = (0, 0, rot_z)
  return e


def text(body, parent, loc, rot, size, mat, align="CENTER"):
  cu = bpy.data.curves.new(f"txt_{body[:8]}", "FONT")
  cu.body = body
  cu.size = size
  cu.align_x = align
  cu.align_y = "CENTER"
  ob = link(bpy.data.objects.new(f"txt_{body[:8]}", cu), parent)
  ob.location = loc
  ob.rotation_euler = rot
  cu.materials.append(mat)
  return ob


# ------------------------------------------------------------------------------------- pitch
def grass_material():
  m = bpy.data.materials.new("grass")
  m.use_nodes = True
  nt = m.node_tree
  b = nt.nodes["Principled BSDF"]
  Lk = nt.links.new
  tc = node(nt, "ShaderNodeTexCoord")
  sep = node(nt, "ShaderNodeSeparateXYZ")
  Lk(tc.outputs["Object"], sep.inputs[0])
  # 20 mowing stripes over the pitch length, parallel to the goal lines
  d = node(nt, "ShaderNodeMath", _operation="DIVIDE")
  d.inputs[1].default_value = L / 20
  Lk(sep.outputs["X"], d.inputs[0])
  fl = node(nt, "ShaderNodeMath", _operation="FLOOR")
  Lk(d.outputs[0], fl.inputs[0])
  md = node(nt, "ShaderNodeMath", _operation="FLOORED_MODULO")
  md.inputs[1].default_value = 2.0
  Lk(fl.outputs[0], md.inputs[0])
  stripe = node(nt, "ShaderNodeMix", _data_type="RGBA")
  stripe.inputs["A"].default_value = (0.038, 0.13, 0.024, 1)
  stripe.inputs["B"].default_value = (0.055, 0.175, 0.033, 1)
  Lk(md.outputs[0], stripe.inputs["Factor"])
  # large-scale patchiness + fine grain
  big = node(nt, "ShaderNodeTexNoise", Scale=0.08, Detail=4.0, Roughness=0.6)
  Lk(tc.outputs["Object"], big.inputs["Vector"])
  bigm = node(nt, "ShaderNodeMapRange", **{"From Min": 0.3, "From Max": 0.7, "To Min": 0.82, "To Max": 1.12})
  Lk(big.outputs["Fac"], bigm.inputs["Value"])
  fine = node(nt, "ShaderNodeTexNoise", Scale=60.0, Detail=8.0, Roughness=0.7)
  Lk(tc.outputs["Object"], fine.inputs["Vector"])
  finem = node(nt, "ShaderNodeMapRange", **{"From Min": 0.25, "From Max": 0.75, "To Min": 0.85, "To Max": 1.1})
  Lk(fine.outputs["Fac"], finem.inputs["Value"])
  mul = node(nt, "ShaderNodeMath", _operation="MULTIPLY")
  Lk(bigm.outputs[0], mul.inputs[0])
  Lk(finem.outputs[0], mul.inputs[1])
  scale = node(nt, "ShaderNodeVectorMath", _operation="SCALE")
  Lk(stripe.outputs["Result"], scale.inputs[0])
  Lk(mul.outputs[0], scale.inputs["Scale"])
  Lk(scale.outputs[0], b.inputs["Base Color"])
  # stripes also differ in sheen (blades mown in opposite directions)
  rough = node(nt, "ShaderNodeMapRange", **{"To Min": 0.62, "To Max": 0.78})
  Lk(md.outputs[0], rough.inputs["Value"])
  Lk(rough.outputs[0], b.inputs["Roughness"])
  blade = node(nt, "ShaderNodeTexNoise", Scale=900.0, Detail=2.0)
  Lk(tc.outputs["Object"], blade.inputs["Vector"])
  bump = node(nt, "ShaderNodeBump", Strength=0.45, Distance=0.01)
  Lk(blade.outputs["Fac"], bump.inputs["Height"])
  Lk(bump.outputs["Normal"], b.inputs["Normal"])
  b.inputs["Specular IOR Level"].default_value = 0.35
  return m


def pitch_markings(parent, mat, w=0.12):
  verts, faces = [], []

  def quad(p):
    faces.append([len(verts) + i for i in range(4)])
    verts.extend(p)

  def seg(a, b):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]]) * w / 2
    quad([(*(a + n), 0), (*(b + n), 0), (*(b - n), 0), (*(a - n), 0)])

  def arc(c, r, a0, a1, n=48):
    ts = np.linspace(a0, a1, n)
    for t0, t1 in zip(ts[:-1], ts[1:]):
      ro, ri = r + w / 2, max(r - w / 2, 0)
      quad([(c[0] + ro * math.cos(t0), c[1] + ro * math.sin(t0), 0), (c[0] + ro * math.cos(t1), c[1] + ro * math.sin(t1), 0),
            (c[0] + ri * math.cos(t1), c[1] + ri * math.sin(t1), 0), (c[0] + ri * math.cos(t0), c[1] + ri * math.sin(t0), 0)])

  # outline + halfway line, centre circle/spot
  for a, b in (((0, -HW), (0, HW)), ((-L, -HW), (-L, HW)), ((0, -HW), (-L, -HW)), ((0, HW), (-L, HW)),
               ((-HL, -HW), (-HL, HW))):
    seg(a, b)
  arc((-HL, 0), 9.15, 0, 2 * math.pi, 96)
  arc((-HL, 0), 0.06, 0, 2 * math.pi, 16)
  for gx, s in ((0.0, -1), (-L, 1)):  # both ends; s = direction into the field
    for depth, half in ((5.5, 9.16), (16.5, 20.16)):
      x1 = gx + s * depth
      seg((gx, -half), (x1, -half)); seg((x1, -half), (x1, half)); seg((x1, half), (gx, half))
    spot = gx + s * 11.0
    arc((spot, 0), 0.06, 0, 2 * math.pi, 16)
    a0 = math.acos(5.5 / 9.15)
    arc((spot, 0), 9.15, (math.pi if s < 0 else 0) - a0, (math.pi if s < 0 else 0) + a0, 40)
    for cy in (-HW, HW):  # corner arcs (quarter circle inside the field)
      angs = {(-1, -HW): (math.pi / 2, math.pi), (-1, HW): (math.pi, 1.5 * math.pi),
              (1, -HW): (0, math.pi / 2), (1, HW): (1.5 * math.pi, 2 * math.pi)}[(s, cy)]
      arc((gx, cy), 1.0, *angs, 12)
  ob = mesh("markings", verts, faces, parent, mat)
  ob.location.z = 0.004
  return ob


def capsule_between(name, a, b, r, mat, parent):
  a, b = Vector(a), Vector(b)
  d = b - a
  bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, vertices=24)
  ob = bpy.context.object
  ob.name = name
  ob.location = (a + b) / 2
  ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
  ob.data.materials.append(mat)
  bpy.ops.object.shade_smooth()
  ob.parent = parent
  return ob


def far_goal(parent, post_mat, net_builder, net_mat):
  """Static goal at the far end (x = -L), mouth facing +x."""
  g = empty("far_goal", parent, (-L, 0, 0), math.pi)
  w, h = 3.66, 2.44
  for nm, a, b in (("fl", (0, -w, 0), (0, -w, h)), ("fr", (0, w, 0), (0, w, h)), ("fc", (0, -w, h), (0, w, h))):
    capsule_between(f"far_{nm}", a, b, 0.06, post_mat, g)
  net_builder(g, net_mat)
  return g


def corner_flags(parent):
  pole = mat_principled("flag_pole", (0.9, 0.9, 0.9), 0.4)
  flag = mat_principled("flag", (0.95, 0.75, 0.02), 0.6)
  for x in (0.0, -L):
    for y in (-HW, HW):
      capsule_between("flagpole", (x, y, 0), (x, y, 1.5), 0.015, pole, parent)
      mesh("flag", [(x, y, 1.5), (x, y, 1.15), (x + (0.35 if x < 0 else -0.35), y, 1.33)], [[0, 1, 2]], parent, flag)


# ------------------------------------------------------------------------------------- crowd
def person_meshes():
  """Three low-poly spectators (seated / standing / arms up), origin at the seat front edge."""
  def build(name, torso_z, arms_up):
    bm = bmesh.new()

    def box(cx, cy, cz, sx, sy, sz, mat_index):
      res = bmesh.ops.create_cube(bm, size=1.0)
      for v in res["verts"]:
        v.co.x = v.co.x * sx + cx
        v.co.y = v.co.y * sy + cy
        v.co.z = v.co.z * sz + cz
      for f in {f for v in res["verts"] for f in v.link_faces}:
        f.material_index = mat_index

    z0, z1 = torso_z
    box(0, 0.12, (z0 + z1) / 2, 0.42, 0.24, z1 - z0, 0)  # torso (shirt)
    if arms_up:
      box(-0.26, 0.10, z1 + 0.2, 0.09, 0.09, 0.55, 0)
      box(0.26, 0.10, z1 + 0.2, 0.09, 0.09, 0.55, 0)
    else:
      box(-0.25, 0.08, z1 - 0.22, 0.09, 0.10, 0.48, 0)
      box(0.25, 0.08, z1 - 0.22, 0.09, 0.10, 0.48, 0)
    box(0, -0.05, z0 - 0.05, 0.38, 0.45, 0.14, 1)  # thighs / lap (trousers)
    res = bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=7, radius=0.11)
    for v in res["verts"]:
      v.co.z += z1 + 0.15
      v.co.y += 0.12
    for f in {f for v in res["verts"] for f in v.link_faces}:
      f.material_index = 2
    res = bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=7, radius=0.113)  # hair: offset up/back
    for v in res["verts"]:
      v.co.z += z1 + 0.175
      v.co.y += 0.145
    for f in {f for v in res["verts"] for f in v.link_faces}:
      f.material_index = 3
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me

  return {"seated": build("p_seated", (0.42, 0.95), False), "standing": build("p_standing", (0.85, 1.4), False),
          "cheer": build("p_cheer", (0.85, 1.4), True)}


def humanoid_meshes(crowd_dir, ratio=0.03):
  """G1 spectators from tools/make_crowd_poses.py (+ export_blender_scene.py): every part decimated
  once, then joined per pose into one mesh (seated, standing, hands on head, clapping with a shape
  key between hands together and apart). Material slots as the box people: shirt (torso, arms),
  trousers (legs), skin (hands), hair (head)."""
  import json
  from pathlib import Path

  global CLAP
  crowd_dir = Path(crowd_dir)
  meta = json.loads((crowd_dir / "blender" / "scene.json").read_text())
  P = np.load(crowd_dir / "blender" / "poses.npz")
  names = json.loads((crowd_dir / "poses.json").read_text())
  parts = []
  dg = bpy.context.evaluated_depsgraph_get()
  for j, g in enumerate(meta["geoms"]):
    if g["kind"] != "mesh":
      continue
    bpy.ops.wm.obj_import(filepath=str(crowd_dir / "blender" / "meshes" / f"{g['mesh']}.obj"), forward_axis="Y", up_axis="Z")
    ob = bpy.context.selected_objects[0]
    dec = ob.modifiers.new("dec", "DECIMATE")
    dec.ratio = ratio
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    v = np.array([x.co[:] for x in me.vertices], float)
    f = [list(pl.vertices) for pl in me.polygons]
    b = g.get("body", "")
    slot = 1 if any(k in b for k in ("hip", "knee", "ankle")) else (2 if ("rubber" in b or "wrist" in b) else
                                                                        (3 if "head" in b else 0))
    parts.append((j, v, f, slot))
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)

  def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

  def verts(frame):
    return np.concatenate([v @ quat_R(P["quat"][frame, j]).T + P["pos"][frame, j] for j, v, _, _ in parts])

  faces, mats, off = [], [], 0
  for _, v, f, slot in parts:
    faces += [[i + off for i in poly] for poly in f]
    mats += [slot] * len(f)
    off += len(v)

  def build(name, frame):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts(frame).tolist(), [], faces)
    me.update()
    for pl, m_i in zip(me.polygons, mats):
      pl.material_index = m_i
    return me

  people = {"seated": build("g1_seated", names["seated"]), "standing": build("g1_standing", names["standing"]),
            "cheer": build("g1_head", names["head"])}  # Juventus fans: hands on the head in disbelief
  clap = names["clap"]
  CLAP = build("g1_clap", clap[0])
  tmp = bpy.data.objects.new("g1_clap_tmp", CLAP)
  tmp.shape_key_add(name="Basis")
  sk = tmp.shape_key_add(name="apart")
  op = verts(clap[len(clap) // 2])
  for i, co in enumerate(op):
    sk.data[i].co = co
  bpy.data.objects.remove(tmp)
  print(f"[stadium] humanoid crowd: {len(parts)} G1 parts, {len(CLAP.vertices)} verts per spectator")
  return people


def clap_mesh(src):
  """Standing spectator clapping: forearms raised in front of the chest; shape key "apart" opens the
  hands (basis = hands together). Built from the standing mesh: its two arm boxes (verts 8-23) are
  replaced by forearms pointing forward."""
  me = src.copy()
  me.name = "p_clap"
  z1 = 1.4
  arm = {0: -1.0, 1: 1.0}  # box index -> side

  # build() makes torso, left arm, right arm, thighs as boxes in that order (8 verts each)
  base = [v.co.copy() for v in me.vertices]
  for b, side in arm.items():
    ids = list(range(8 + 8 * b, 16 + 8 * b))
    c = sum((base[i] for i in ids), Vector()) / 8
    for i in ids:
      d = base[i] - c
      # forearm: long along y (forward), hands near the centre line
      me.vertices[i].co = Vector((side * 0.06 + (0.045 if d.x > 0 else -0.045), -0.12 + (0.15 if d.y > 0 else -0.15),
                                  z1 - 0.18 + (0.045 if d.z > 0 else -0.045)))
  ob_tmp = bpy.data.objects.new("clap_tmp", me)
  ob_tmp.shape_key_add(name="Basis")
  sk = ob_tmp.shape_key_add(name="apart")
  for b, side in arm.items():
    for i in range(8 + 8 * b, 16 + 8 * b):
      sk.data[i].co.x += side * 0.13
  bpy.data.objects.remove(ob_tmp)
  return me


def applause(frame: int, fps: float, duration_s: float = 40.0, rate_hz: float = 2.3, seed: int = 7):
  """From scene `frame` on, every seated/standing spectator stands and claps: their instancers are
  hidden and replaced by three clapping groups (shape-key cycles a third of a clap apart)."""
  rng = random.Random(seed)
  period = fps / rate_hz
  if not CROWD:
    return
  base = CLAP if CLAP is not None else clap_mesh(CROWD[0][3])
  claps = [base, base.copy(), base.copy()]  # copies before any keyframes (a copy would carry them)
  for gi, me in enumerate(claps):
    kb = me.shape_keys.key_blocks["apart"]
    f = frame + gi * period / 3
    while f < frame + duration_s * fps:
      for k, v in ((0.0, 1.0), (0.5, 0.0)):
        kb.value = v
        kb.keyframe_insert("value", frame=f + k * period)
      f += period
  for host, P, root, _ in CROWD:
    for fr, hide in ((1, False), (frame - 1, False), (frame, True)):
      host.hide_render = hide
      host.keyframe_insert("hide_render", frame=fr)
    groups = [[], [], []]
    for pt in P:
      groups[rng.randrange(3)].append(pt)
    for gi, pts in enumerate(groups):
      if not pts:
        continue
      h = mesh(f"{host.name}_ovation{gi}", pts, [], root)
      h.instance_type = "VERTS"
      h.show_instancer_for_render = False
      h.show_instancer_for_viewport = False
      for fr, hide in ((1, True), (frame - 1, True), (frame, False)):
        h.hide_render = hide
        h.keyframe_insert("hide_render", frame=fr)
      link(bpy.data.objects.new(f"{h.name}_person", claps[gi]), h)
  print(f"[stadium] ovation from frame {frame}: {sum(len(c[1]) for c in CROWD)} spectators clapping")


def crowd_materials():
  """Per-instance random colours (Object Info > Random): mostly dark winter jackets, black/white,
  some navy/grey/red; skin tones; dark trousers."""
  def ramp_mat(name, stops, rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    oi = node(nt, "ShaderNodeObjectInfo")
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.interpolation = "CONSTANT"
    el = r.color_ramp.elements
    while len(el) < len(stops):
      el.new(0.5)
    for e, (pos, col) in zip(el, stops):
      e.position = pos
      e.color = (*col, 1)
    nt.links.new(oi.outputs["Random"], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    return m

  # a cold April night: mostly dark coats and black/white scarves, few bright colours
  shirt = ramp_mat("crowd_shirt", [(0.0, (0.015, 0.015, 0.018)), (0.18, (0.45, 0.45, 0.44)), (0.26, (0.03, 0.03, 0.035)),
                                   (0.45, (0.025, 0.04, 0.09)), (0.58, (0.12, 0.12, 0.13)), (0.66, (0.28, 0.03, 0.03)),
                                   (0.7, (0.05, 0.05, 0.055)), (0.86, (0.3, 0.3, 0.3)), (0.93, (0.06, 0.1, 0.18))])
  trousers = ramp_mat("crowd_trousers", [(0.0, (0.02, 0.02, 0.03)), (0.5, (0.05, 0.07, 0.12)), (0.8, (0.12, 0.1, 0.08))])
  skin = ramp_mat("crowd_skin", [(0.0, (0.55, 0.38, 0.28)), (0.3, (0.75, 0.55, 0.42)), (0.65, (0.35, 0.22, 0.14)),
                                 (0.85, (0.62, 0.45, 0.33))], rough=0.6)
  hair = ramp_mat("crowd_hair", [(0.0, (0.01, 0.008, 0.006)), (0.45, (0.06, 0.035, 0.02)), (0.8, (0.2, 0.15, 0.08)),
                                 (0.92, (0.35, 0.33, 0.3))], rough=0.7)
  return shirt, trousers, skin, hair


def steward_material():
  return mat_principled("steward", (0.85, 0.9, 0.05), 0.5, emit=(0.85, 0.9, 0.05), strength=0.15)


# ------------------------------------------------------------------------------------- stands
def stand(name, parent, length, loc, rot_z, mats, people, rng, ribbon_texts):
  """One straight two-tier stand. Local frame: pitch toward -y, length along x centred at 0,
  front edge (first row) at y = 0, z = 1.0."""
  root = empty(name, parent, loc, rot_z)
  concrete, seat, facade, roof_mat, light_mat, ribbon_mat, ribbon_txt = mats[:7]
  hx = length / 2
  rows1, d1, r1 = 24, 0.85, 0.42
  rows2, d2, r2 = 20, 0.8, 0.52
  gap_y, gap_z = 2.5, 3.2
  prof = [(0.0, 0.0), (0.0, 1.0)]  # (y, z) stepped profile, starting at the pitch-side wall
  y, z = 0.0, 1.0
  row_pts = []
  for i in range(rows1):
    row_pts.append((y + 0.3, z))
    prof += [(y + d1, z), (y + d1, z + r1)]
    y, z = y + d1, z + r1
  y1, z1 = y, z
  facade_z = (z1, z1 + gap_z)
  prof += [(y, z + gap_z)]
  z += gap_z
  y2_0 = y + gap_y
  prof += [(y2_0, z)]
  y = y2_0
  for i in range(rows2):
    row_pts.append((y + 0.3, z))
    prof += [(y + d2, z), (y + d2, z + r2)]
    y, z = y + d2, z + r2
  top_y, top_z = y, z
  prof += [(top_y, top_z + 4.0)]
  # extrude the profile along x
  verts, faces = [], []
  for (py, pz) in prof:
    verts += [(-hx, py, pz), (hx, py, pz)]
  for k in range(len(prof) - 1):
    a = 2 * k
    faces.append([a, a + 1, a + 3, a + 2])
  mesh(f"{name}_tiers", verts, faces, root, concrete)
  # seat strips on each tread (coloured seats show between people)
  sv, sf = [], []
  for (py, pz) in row_pts:
    k = len(sv)
    sv += [(-hx, py - 0.25, pz + 0.01), (hx, py - 0.25, pz + 0.01), (hx, py + 0.25, pz + 0.01), (-hx, py + 0.25, pz + 0.01)]
    sf.append([k, k + 1, k + 2, k + 3])
  mesh(f"{name}_seats", sv, sf, root, seat)
  # LED ribbon on the facade between the tiers
  ob = mesh(f"{name}_ribbon", [(-hx, y1 - 0.02, facade_z[0] + 0.6), (hx, y1 - 0.02, facade_z[0] + 0.6),
                                (hx, y1 - 0.02, facade_z[0] + 1.6), (-hx, y1 - 0.02, facade_z[0] + 1.6)], [[0, 1, 2, 3]], root, ribbon_mat)
  for i, x in enumerate(np.arange(-hx + 12, hx - 6, 24)):
    text(ribbon_texts[i % len(ribbon_texts)], root, (x, y1 - 0.05, facade_z[0] + 1.1), (math.pi / 2, 0, 0), 0.75, ribbon_txt)
  # roof: cantilever from behind the top row to above the lower tier, floodlights on its front edge
  front_y, roof_z = 3.0, top_z + 6.0
  mesh(f"{name}_roof", [(-hx - 2, front_y, roof_z), (hx + 2, front_y, roof_z), (hx + 2, top_y + 3, roof_z + 3),
                        (-hx - 2, top_y + 3, roof_z + 3)], [[0, 1, 2, 3]], root, roof_mat)
  mesh(f"{name}_roof_fascia", [(-hx - 2, front_y, roof_z - 1.2), (hx + 2, front_y, roof_z - 1.2), (hx + 2, front_y, roof_z),
                               (-hx - 2, front_y, roof_z)], [[0, 1, 2, 3]], root, roof_mat)
  lv, lf = [], []
  for x in np.arange(-hx + 1.5, hx - 1.0, 3.2):
    k = len(lv)
    lv += [(x - 1.1, front_y - 0.05, roof_z - 1.05), (x + 1.1, front_y - 0.05, roof_z - 1.05),
           (x + 1.1, front_y - 0.05, roof_z - 0.35), (x - 1.1, front_y - 0.05, roof_z - 0.35)]
    lf.append([k, k + 1, k + 2, k + 3])
  lamps = mesh(f"{name}_lamps", lv, lf, root, light_mat)
  lamps.visible_shadow = False
  # spectators: jittered seat grid, ~6 % empty, three poses
  pts = {k: [] for k in people}
  for (py, pz) in row_pts:
    for x in np.arange(-hx + 0.4, hx - 0.4, 0.55):
      if rng.random() < 0.06:
        continue
      r = rng.random()
      kind = "seated" if r < 0.45 else ("standing" if r < 0.87 else "cheer")
      pt = (x + rng.uniform(-0.09, 0.09), py + rng.uniform(-0.05, 0.05), pz)
      if KEEP_CLEAR:  # a camera position on a gantry in the stand: no spectator in front of the lens
        c, s_ = math.cos(rot_z), math.sin(rot_z)
        w = (loc[0] + c * pt[0] - s_ * pt[1], loc[1] + s_ * pt[0] + c * pt[1], loc[2] + pt[2])
        if any(math.dist(w, k) < KEEP_CLEAR_R for k in KEEP_CLEAR):
          continue
      pts[kind].append(pt)
  for kind, P in pts.items():
    host = mesh(f"{name}_crowd_{kind}", P, [], root)
    host.instance_type = "VERTS"
    host.show_instancer_for_render = False
    host.show_instancer_for_viewport = False
    person = link(bpy.data.objects.new(f"{name}_person_{kind}", people[kind]), host)  # meshes face -y = pitch
    if kind != "cheer":
      CROWD.append((host, P, root, people["standing"]))
    if CLAP is None:  # box people: soften the boxes (evaluated once, shared by instances)
      bev = person.modifiers.new("round", "BEVEL")
      bev.width, bev.segments = 0.06, 2
  # stewards in high-vis along the front, facing the crowd
  st = [(x, -0.6, 0.0) for x in np.arange(-hx + 3, hx - 3, 9.0) + rng.uniform(-1, 1)]
  host = mesh(f"{name}_stewards", st, [], root)
  host.instance_type = "VERTS"
  host.show_instancer_for_render = False
  stw = link(bpy.data.objects.new(f"{name}_steward", people["standing"].copy()), host)
  stw.rotation_euler = (0, 0, math.pi)  # stewards watch the crowd
  stw.data.materials.clear()
  for m in (mats[7], mats[8], mats[9], mats[10]):
    stw.data.materials.append(m)
  return root, (top_y, top_z, roof_z, front_y)


def facing(n):
  """Euler for an upright text object whose readable side faces horizontal direction n."""
  return (math.pi / 2, 0, math.atan2(n[0], -n[1]))


def board_ring(parent, txt_mats, texts):
  """LED perimeter boards 4 m outside the touchlines and 5 m behind the goal lines."""
  bg = mat_principled("board_bg", (0.01, 0.02, 0.08), 0.4, emit=(0.02, 0.05, 0.25), strength=1.2)
  runs = [((5.0, -30.0), (5.0, 30.0)), ((-L - 5, -30.0), (-L - 5, 30.0)),
          ((3.0, -HW - 4), (-L - 3, -HW - 4)), ((3.0, HW + 4), (-L - 3, HW + 4))]
  i = 0
  for (x0, y0), (x1, y1) in runs:
    mesh("boards", [(x0, y0, 0), (x1, y1, 0), (x1, y1, 0.9), (x0, y0, 0.9)], [[0, 1, 2, 3]], parent, bg)
    a, b = np.array([x0, y0]), np.array([x1, y1])
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    if n @ (np.array([-HL, 0.0]) - (a + b) / 2) < 0:
      n = -n
    for j in range(int(np.linalg.norm(b - a) // 12)):
      p = a + d * (6 + 12 * j) + n * 0.03
      text(texts[i % len(texts)], parent, (p[0], p[1], 0.45), facing(n), 0.55, txt_mats[i % len(txt_mats)])
      i += 1


def floodlights(parent, roof_z, energy=5.0e3):
  """Area lights at the roof fronts (where the lamp strips are), aimed across the pitch; a weak
  overhead fill keeps the pitch evenly lit like a real floodlit ground."""
  lights = []
  for side in (-1, 1):  # long sides, roof front 12 m outside the touchline
    for x in np.linspace(-L + 4, 4, 10):
      lights.append(((x, side * (HW + 12), roof_z - 0.7), (x, -side * 6.0, 0.0)))
  for xe, aim in ((13.0, -24.0), (-L - 13, -L + 24)):  # ends
    for y in np.linspace(-24, 24, 5):
      lights.append(((xe, y, roof_z - 0.7), (aim, y * 0.5, 0.0)))
  for i, (p, t) in enumerate(lights):
    l = link(bpy.data.objects.new(f"flood{i}", bpy.data.lights.new(f"flood{i}", "AREA")), parent)
    l.data.shape = "RECTANGLE"
    l.data.size, l.data.size_y = 6.0, 1.5
    l.data.energy = energy
    l.data.color = (1.0, 0.97, 0.93)
    l.data.spread = math.radians(80)
    l.location = p
    l.rotation_euler = (Vector(p) - Vector(t)).to_track_quat("Z", "Y").to_euler()
    l.visible_camera = False
  fill = link(bpy.data.objects.new("fill", bpy.data.lights.new("fill", "AREA")), parent)
  fill.data.shape = "RECTANGLE"
  fill.data.size, fill.data.size_y = L, W
  fill.data.energy = 1.5e3
  fill.location = (-HL, 0, 50)
  fill.visible_camera = False


def build(parent, post_mat, net_builder, net_mat, seed=3, crowd_dir=None):
  rng = random.Random(seed)
  # ground: grass (pitch + run-off), dark surround
  grass = grass_material()
  mesh("grass", [(-L - 7, -HW - 6, 0), (7, -HW - 6, 0), (7, HW + 6, 0), (-L - 7, HW + 6, 0)], [[0, 1, 2, 3]], parent, grass)
  surround = mat_principled("surround", (0.02, 0.03, 0.02), 0.9)
  mesh("surround", [(-L - 40, -HW - 40, -0.01), (40, -HW - 40, -0.01), (40, HW + 40, -0.01), (-L - 40, HW + 40, -0.01)],
       [[0, 1, 2, 3]], parent, surround)
  line = mat_principled("line", (0.85, 0.86, 0.84), 0.7)
  pitch_markings(parent, line)
  far_goal(parent, post_mat, net_builder, net_mat)
  corner_flags(parent)

  concrete = mat_principled("concrete", (0.11, 0.11, 0.115), 0.85)
  seat = mat_principled("seats", (0.02, 0.02, 0.025), 0.5)
  facade = mat_principled("facade", (0.04, 0.04, 0.05), 0.6)
  roof = mat_principled("roof", (0.05, 0.05, 0.055), 0.6)
  lamp = mat_principled("lamp", (1, 1, 1), 0.3, emit=(1.0, 0.97, 0.9), strength=60.0)
  ribbon = mat_principled("ribbon", (0.0, 0.0, 0.0), 0.4, emit=(0.0, 0.05, 0.28), strength=2.0)
  ribbon_txt = mat_principled("ribbon_txt", (1, 1, 1), 0.4, emit=(0.95, 0.95, 1.0), strength=5.0)
  shirt, trousers, skin, hair = crowd_materials()
  stw = steward_material()
  people = humanoid_meshes(crowd_dir) if crowd_dir else person_meshes()
  for me in people.values():
    for m in (shirt, trousers, skin, hair):
      me.materials.append(m)
  if CLAP is not None:
    for m in (shirt, trousers, skin, hair):
      CLAP.materials.append(m)
  mats = (concrete, seat, facade, roof, lamp, ribbon, ribbon_txt, stw, trousers, skin, hair)
  ribbon_texts = ["OVERHEAD KICK", "G1  29 DOF", "MUJOCO WARP", "TURIN  3 . 4 . 2018"]
  front_off = 9.0  # first row 9 m outside the lines
  stands = []
  stands.append(stand("stand_n", parent, L + 18, (-HL, HW + front_off, 0), 0.0, mats, people, rng, ribbon_texts))
  stands.append(stand("stand_s", parent, L + 18, (-HL, -HW - front_off, 0), math.pi, mats, people, rng, ribbon_texts))
  stands.append(stand("stand_e", parent, W + 18, (front_off + 1, 0, 0), -math.pi / 2, mats, people, rng, ribbon_texts))
  stands.append(stand("stand_w", parent, W + 18, (-L - front_off - 1, 0, 0), math.pi / 2, mats, people, rng, ribbon_texts))
  # angled corner stands + a big screen above the far corner
  top_z, roof_z = stands[0][1][1], stands[0][1][2]
  for cx, cy in ((0.0, HW), (0.0, -HW), (-L, HW), (-L, -HW)):  # angled corner stands
    d = np.array([1.0 if cx == 0 else -1.0, 1.0 if cy > 0 else -1.0]) / math.sqrt(2)  # outward diagonal
    c = np.array([cx, cy]) + d * 15.5
    stand("stand_corner", parent, 30.0, (c[0], c[1], 0), math.atan2(-d[0], d[1]), mats, people, rng, ribbon_texts)
  screen = mat_principled("screen", (0, 0, 0), 0.3, emit=(0.02, 0.03, 0.1), strength=2.0)
  c, t = np.array([-L - front_off - 1, HW + front_off + 1]), np.array([0.7071, 0.7071])
  sv = [(*(c - 6 * t), top_z + 1), (*(c + 6 * t), top_z + 1), (*(c + 6 * t), top_z + 8), (*(c - 6 * t), top_z + 8)]
  mesh("screen", sv, [[0, 1, 2, 3]], parent, screen)
  txt = mat_principled("screen_txt", (1, 1, 1), 0.4, emit=(1, 1, 1), strength=6.0)
  n = np.array([0.7071, -0.7071])
  text("1 - 0", parent, (*(c + 0.05 * n), top_z + 4.5), facing(n), 3.5, txt)
  # perimeter boards
  board_txt = [mat_principled("btxt_w", (1, 1, 1), 0.4, emit=(1, 1, 1), strength=4.0),
               mat_principled("btxt_y", (1, 0.8, 0.1), 0.4, emit=(1, 0.75, 0.05), strength=4.0),
               mat_principled("btxt_c", (0.2, 0.9, 1), 0.4, emit=(0.2, 0.85, 1), strength=4.0)]
  board_ring(parent, board_txt, ["mjlab", "GVHMR", "BeyondMimic", "MuJoCo Warp", "rsl_rl", "GMR", "Unitree G1"])
  floodlights(parent, roof_z)
