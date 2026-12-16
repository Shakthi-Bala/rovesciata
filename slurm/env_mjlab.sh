# Source from the repo root: environment for running mjlab on a SLURM cluster (written for WPI Turing).
# GPU nodes lack the libglvnd EGL loader -> render with OSMesa (see tools/gl_run.py).
# Do NOT put the osmesa env's lib/ on LD_LIBRARY_PATH (segfaults torch imports).
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
# libOSMesa from a conda env with mesalib (setup/install.sh): override OSMESA_LIB or ENVS for your cluster
export OSMESA_LIB=${OSMESA_LIB:-${ENVS:-/scratch/$USER/envs}/osmesa/lib/libOSMesa.so.8}
MJPY="third_party/mjlab/.venv/bin/python tools/gl_run.py"
# GPU nodes have no git binary; rsl_rl imports GitPython (code-state logging is try/except'd).
export GIT_PYTHON_REFRESH=quiet
export PYTHONUNBUFFERED=1  # live log lines in SLURM output files
