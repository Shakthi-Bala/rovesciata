"""Turn a dumped rollout (eval_render_local.py --dump-states) into a Blender-ready scene:
meshes as OBJ + every rendered geom's world pose per frame (tools/blender_render.py reads it).

  third_party/mjlab/.venv/bin/python tools/export_blender_scene.py outputs/eval/<run> [--out <dir>]

Rendered geoms: the robot's visual meshes (group 2), the ball and the goal frame/net. Poses are
relative to the rendered env's origin. Mesh vertices are MuJoCo's processed ones (re-centred and
re-oriented at compile time), so geom pose x mesh vertex = world point, exactly as in MuJoCo.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("run", type=Path, help="dir with model.mjb + states.npz")
  ap.add_argument("--out", type=Path, default=None, help="default: <run>/blender")
  a = ap.parse_args()
  out = a.out or a.run / "blender"
  (out / "meshes").mkdir(parents=True, exist_ok=True)

  m = mujoco.MjModel.from_binary_path(str(a.run / "model.mjb"))
  st = np.load(a.run / "states.npz")
  qpos, origin = st["qpos"], st["env_origin"]
  d = mujoco.MjData(m)

  geoms, ids = [], []
  for g in range(m.ngeom):
    root = m.body(m.body_rootid[m.geom_bodyid[g]]).name
    gtype = int(m.geom_type[g])
    if root.startswith("robot"):
      if not (gtype == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 2):
        continue  # collision proxies
      kind, mat = "mesh", m.material(m.geom_matid[g]).name.split("/")[-1] if m.geom_matid[g] >= 0 else "silver"
    elif root.startswith("ball"):
      kind, mat = "sphere", "ball"
    elif root.startswith("goal"):
      kind = {mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule", mujoco.mjtGeom.mjGEOM_BOX: "box"}[gtype]
      mat = "net" if kind == "box" else "post"
    else:
      continue  # terrain: Blender builds its own pitch
    body = m.body(m.geom_bodyid[g]).name
    info = {"name": f"{body.replace('/', '_')}_{g}", "body": body, "kind": kind, "material": mat,
            "size": m.geom_size[g].tolist(), "rgba": m.geom_rgba[g].tolist(), "static": root.startswith("goal")}
    if kind == "mesh":
      mid = int(m.geom_dataid[g])
      name = m.mesh(mid).name.replace("/", "_")
      path = out / "meshes" / f"{name}.obj"
      if not path.exists():
        v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        with open(path, "w") as fh:
          fh.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in m.mesh_vert[v0:v0 + nv])
          fh.writelines(f"f {i + 1} {j + 1} {k + 1}\n" for i, j, k in m.mesh_face[f0:f0 + nf])
      info["mesh"] = name
    geoms.append(info)
    ids.append(g)

  T, G = len(qpos), len(ids)
  pos = np.zeros((T, G, 3), np.float32)
  quat = np.zeros((T, G, 4), np.float32)  # wxyz
  q = np.zeros(4)
  for t in range(T):
    d.qpos[:] = qpos[t]
    mujoco.mj_kinematics(m, d)
    for j, g in enumerate(ids):
      pos[t, j] = d.geom_xpos[g] - origin
      mujoco.mju_mat2Quat(q, d.geom_xmat[g])
      quat[t, j] = q

  meta = {"dt": float(st["dt"]), "frames": T, "geoms": geoms}
  for k in ("contact_point_m", "goal_center_m", "goal_dir"):
    if k in st:
      meta[k] = st[k].tolist()
  # pelvis + ball tracks for the camera
  meta["pelvis_geom"] = next(j for j, gi in enumerate(geoms) if gi["body"].endswith("pelvis"))
  meta["ball_geom"] = next((j for j, gi in enumerate(geoms) if gi["kind"] == "sphere"), None)  # Zidane: none
  np.savez(out / "poses.npz", pos=pos, quat=quat)
  (out / "scene.json").write_text(json.dumps(meta, indent=1))
  print(f"[export] {G} geoms x {T} frames -> {out}")


if __name__ == "__main__":
  main()
