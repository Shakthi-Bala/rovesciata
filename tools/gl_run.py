"""Run a python module or script with MuJoCo's GL backend set up for this cluster.

The GPU nodes have NVIDIA's libEGL_nvidia but no libglvnd `libEGL.so.1`, so EGL can't
load and we render with OSMesa (libs from /scratch/sbalamurugan/envs/osmesa, see
slurm/env_mjlab.sh). With MUJOCO_GL=osmesa, `import mujoco` raises
  AttributeError: 'NoneType' object has no attribute 'glGetError'
unless PyOpenGL is imported *before* mujoco, so this launcher pre-imports it.

  python tools/gl_run.py -m mjlab.scripts.train <args...>
  python tools/gl_run.py tools/eval_render_local.py <args...>
"""

import os
import runpy
import sys

if os.environ.get("MUJOCO_GL", "").lower() == "osmesa":
  os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
  import OpenGL.GL  # noqa: F401  (must precede `import mujoco`)

if len(sys.argv) < 2:
  sys.exit(__doc__)
if sys.argv[1] == "-m":
  mod, sys.argv = sys.argv[2], sys.argv[2:]
  runpy.run_module(mod, run_name="__main__", alter_sys=True)
else:
  path, sys.argv = sys.argv[1], sys.argv[1:]
  sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
  runpy.run_path(path, run_name="__main__")
