"""Run a python module or script with MuJoCo's GL backend set up for this cluster.

The GPU nodes have NVIDIA's libEGL_nvidia but no libglvnd `libEGL.so.1`, so EGL can't
load and we render with OSMesa from a conda mesalib env (path in $OSMESA_LIB, see
slurm/env_mjlab.sh). Two traps this launcher avoids:
  * putting that env's lib/ on LD_LIBRARY_PATH shadows libstdc++/libz/... for torch and
    segfaults on import -> instead dlopen libOSMesa by absolute path (its $ORIGIN rpath
    finds its own deps); PyOpenGL then finds it by soname.
  * libOSMesa drags in LLVM 19 with global symbols; if it is loaded before torch._dynamo
    (triton) the import segfaults -> load torch + tensordict first, then OSMesa.
  * with MUJOCO_GL=osmesa, `import mujoco` raises
      AttributeError: 'NoneType' object has no attribute 'glGetError'
    unless PyOpenGL is imported *before* mujoco.
  * the mjlab venv must use a uv-managed python (`uv sync --managed-python`): on the
    miniconda base python, torch picks up miniconda's old libstdc++ and libLLVM can't load.

  python tools/gl_run.py -m mjlab.scripts.train <args...>
  python tools/gl_run.py tools/eval_render_local.py <args...>
"""

import os
import runpy
import sys

if os.environ.get("MUJOCO_GL", "").lower() == "osmesa":
  os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
  import tensordict  # noqa: F401
  import torch._dynamo  # noqa: F401

  if os.environ.get("OSMESA_LIB"):
    import ctypes

    ctypes.CDLL(os.environ["OSMESA_LIB"], mode=ctypes.RTLD_GLOBAL)
  import OpenGL.GL  # noqa: F401  (must precede `import mujoco`)



def _retry_tensorboard_writes():
  """The Ceph home/scratch filesystems occasionally return EAGAIN (BlockingIOError) on
  append; tensorboard's writer doesn't retry, which killed a 3 h run at iter 14950/15000."""
  try:
    from tensorboard.compat.tensorflow_stub.io import gfile
  except ImportError:
    return
  import time

  orig = gfile.LocalFileSystem._write

  def _write(self, *args, **kwargs):
    for attempt in range(20):
      try:
        return orig(self, *args, **kwargs)
      except BlockingIOError:
        time.sleep(0.5 * (attempt + 1))
    return orig(self, *args, **kwargs)

  gfile.LocalFileSystem._write = _write


_retry_tensorboard_writes()

# Register this repo's mjlab tasks (src/g1kick: G1-Kick-Ball-Flat) before train/play parse args.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import g1kick  # noqa: E402,F401

if len(sys.argv) < 2:
  sys.exit(__doc__)
if sys.argv[1] == "-m":
  mod, sys.argv = sys.argv[2], sys.argv[2:]
  runpy.run_module(mod, run_name="__main__", alter_sys=True)
else:
  path, sys.argv = sys.argv[1], sys.argv[1:]
  sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
  runpy.run_path(path, run_name="__main__")
