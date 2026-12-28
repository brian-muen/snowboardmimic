"""Evaluate one full approach per environment with the training success rules."""

import argparse

import mjlab.tasks  # noqa: F401
import torch
from g1_snowboard.evaluation import FAULTS, evaluate, make_env, probe  # noqa: F401
from g1_snowboard.wm_trainer import Policy


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--seed", type=int, default=8642)
  parser.add_argument("--sweep", action="store_true")
  args = parser.parse_args()
  policy = Policy.load(args.checkpoint, args.device).eval()
  env = make_env(args.device, args.seed, args.sweep)
  try:
    _, summary, faults = probe(env, policy)
    print(summary)
    tricks = env.cfg.events["reset_rider"].params["tricks"]
    for i, name in enumerate(tricks):
      rows = faults[i::len(tricks)]
      print(name, "clean", int((~rows.any(1)).sum()), "/", len(rows),
            *(f"{k}={v}" for k, v in zip(FAULTS, rows.sum(0).tolist()) if v))
  finally:
    env.close()
