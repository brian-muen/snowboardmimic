"""Measure board yaw and whole-system travel after confirmed landing, independent of rewards."""

import argparse
from dataclasses import replace

import numpy as np
import torch

from g1_snowboard.evaluation import make_env
from g1_snowboard.mdp import snow
from g1_snowboard.wm_trainer import Policy


def heading_change(direction, normal):
  """Unwrapped angle in the local slope frame (terrain slopes along x)."""
  downhill = direction[:, 0] * normal[:, 2] - direction[:, 2] * normal[:, 0]
  across = direction[:, 1]
  if np.hypot(downhill, across).min() < 1e-3:
    return np.nan
  angle = np.unwrap(np.arctan2(across, downhill))
  return np.degrees(angle[-1] - angle[0])


def measure(trace, steps):
  # Use a centered difference for COM velocity. Never span an episode reset.
  hit = np.flatnonzero((trace[:, 9] > 0) & (trace[:, 10] > 0))
  if not hit.size:
    return None
  start = hit[0]
  stop = start + steps + 1
  if start == 0 or stop >= len(trace) or not trace[stop, 10]:
    return None
  normal = trace[start:stop, 6:9]
  board = trace[start:stop, 3:6]
  travel = trace[start + 1:stop + 1, :3] - trace[start - 1:stop - 1, :3]
  return heading_change(board, normal), heading_change(travel, normal)


@torch.no_grad()
def replay(env, policy):
  s = snow(env)
  obs, _ = env.reset()
  data = env.scene["robot"].data
  alive = torch.ones_like(s.trick_done)
  rows = []
  steps = round(0.5 / env.step_dt)
  for _ in range(env.max_episode_length):
    obs, _, term, timeout, _ = env.step(policy(obs["actor"]))
    alive &= ~(term | timeout)
    com = data.data.subtree_com[:, data.indexing.root_body_id].reshape(env.num_envs, 3)
    normal = s.park.base_normal(s.board_pos[:, 0], s.lane)
    rows.append(torch.cat([com, s.board_axis(0), normal, s.just_landed[:, None],
                           alive[:, None]], -1))
    if not alive.any():
      break
  return torch.stack(rows).cpu().numpy(), steps


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--seed", type=int, default=8642)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--snow-density", type=float, help="Sidewall density in kg/m³, zero disables plowing")
  args = parser.parse_args()
  if args.snow_density is not None and not 0 <= args.snow_density <= 1000:
    parser.error("Expected a density between 0 and 1000 kg/m³")
  policy = Policy.load(args.checkpoint, args.device).eval()
  env = make_env(args.device, args.seed, sweep=True)
  try:
    if args.snow_density is not None:
      model = snow(env).model
      model.cfg = replace(model.cfg, snow_density=args.snow_density)
    names = env.cfg.events["reset_rider"].params["tricks"]
    dt = env.step_dt
    rows, steps = replay(env, policy)
  finally:
    env.close()
  valid = []
  for i, trace in enumerate(rows.transpose(1, 0, 2)):
    angles = measure(trace, steps)
    if angles is None or not np.isfinite(angles).all():
      continue
    valid.append(angles)
    print(f"{names[i % len(names)]} variant={i // len(names)} "
          f"yaw_deg={angles[0]:.2f} travel_deg={angles[1]:.2f}")
  print(f"Complete windows: {len(valid)}/{rows.shape[1]}")
  for seconds in (4, 5):
    step = round(seconds / dt) - 1
    remaining = int(rows[step, :, 10].sum()) if step < len(rows) else 0
    print(f"Active at {seconds}s: {remaining}/{rows.shape[1]}")
  if valid:
    yaw, travel = np.abs(valid).T
    print(f"Median absolute changes: board {np.median(yaw):.2f}°, travel {np.median(travel):.2f}°")
    print(f"Board >30° and travel <10°: {((yaw > 30) & (travel < 10)).sum()}/{len(valid)}")


if __name__ == "__main__":
  main()
