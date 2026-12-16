"""Widen an rsl_rl checkpoint's observation inputs so a policy can continue training with new
observation terms appended at the END of the actor/critic observation vectors.

New input columns get zero weights in the first layer (so the widened policy behaves exactly
like the old one at first), fixed normalizer scales (the running normalizer's sample count is
already huge, so it would barely adapt them), and zero Adam moments.

  python tools/expand_checkpoint.py --src <model.pt> --dst <model.pt> \
      --actor-extra 3:3.0 3:6.0 --critic-extra 3:3.0 3:6.0 1:0.5
  (each item = n_new_columns:normalizer_std; mean is set to 0)
"""

import argparse
from pathlib import Path

import torch


def parse(items):
  out = []
  for it in items:
    n, std = it.split(":")
    out.extend([float(std)] * int(n))
  return torch.tensor(out)


def widen_model(sd: dict, new_std: torch.Tensor) -> tuple[int, int]:
  k = len(new_std)
  w = sd["mlp.0.weight"]
  old_in = w.shape[1]
  sd["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], k, dtype=w.dtype)], dim=1)
  if "obs_normalizer._mean" in sd:
    sd["obs_normalizer._mean"] = torch.cat([sd["obs_normalizer._mean"], torch.zeros(1, k)], dim=1)
    sd["obs_normalizer._var"] = torch.cat([sd["obs_normalizer._var"], new_std[None] ** 2], dim=1)
    sd["obs_normalizer._std"] = torch.cat([sd["obs_normalizer._std"], new_std[None]], dim=1)
  return old_in, old_in + k


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True)
  ap.add_argument("--dst", required=True)
  ap.add_argument("--actor-extra", nargs="*", default=[])
  ap.add_argument("--critic-extra", nargs="*", default=[])
  a = ap.parse_args()

  ck = torch.load(a.src, map_location="cpu", weights_only=False)
  shapes = {}
  for key, extra in (("actor_state_dict", a.actor_extra), ("critic_state_dict", a.critic_extra)):
    if extra:
      w = ck[key]["mlp.0.weight"]
      old, new = widen_model(ck[key], parse(extra))
      # Adam moments are matched to their layer by shape below: two first layers of the same shape
      # widened by different amounts would be ambiguous.
      if shapes.get((w.shape[0], old), new) != new:
        raise SystemExit(f"actor and critic first layers are both {tuple(w.shape)} but widened differently; "
                         "cannot match the optimizer moments by shape")
      shapes[(w.shape[0], old)] = new
      print(f"{key}: inputs {old} -> {new}")

  # Adam moments of the widened first-layer weights (matched by shape).
  for st in ck["optimizer_state_dict"]["state"].values():
    for name in ("exp_avg", "exp_avg_sq"):
      t = st.get(name)
      if t is not None and t.dim() == 2 and tuple(t.shape) in shapes:
        new = shapes[tuple(t.shape)]
        st[name] = torch.cat([t, torch.zeros(t.shape[0], new - t.shape[1], dtype=t.dtype)], dim=1)

  Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
  torch.save(ck, a.dst)
  print(f"wrote {a.dst} (iter {ck['iter']})")


if __name__ == "__main__":
  main()
