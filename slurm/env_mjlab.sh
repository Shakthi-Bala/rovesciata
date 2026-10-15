# Source from the repo root: environment for running mjlab on the Turing cluster.
# GPU nodes lack the libglvnd EGL loader -> render with OSMesa (see tools/gl_run.py).
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LD_LIBRARY_PATH=/scratch/sbalamurugan/envs/osmesa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
MJPY="third_party/mjlab/.venv/bin/python tools/gl_run.py"
