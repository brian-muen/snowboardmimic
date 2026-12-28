"""Compare the same Ride policy on nominal and randomized snow, one episode per start."""

import argparse

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from g1_snowboard.mdp import snow
from g1_snowboard.wm_trainer import Policy


@torch.no_grad()
def evaluate(env, policy, seed, randomized):
  obs, _ = env.reset(seed=seed)
  s = snow(env)
  if randomized:
    # Sample separately after reset to keep the original initial poses and commands.
    rng = torch.Generator(device=env.device).manual_seed(seed + 1)
    s.dynamics.uniform_(-1, 1, generator=rng).mul_(s.dynamics_ranges)
  alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  finished = torch.zeros_like(alive)
  for _ in range(env.max_episode_length):
    obs, _, term, timeout, _ = env.step(policy(obs["actor"]))
    finished |= alive & ~term & env.termination_manager.get_term("finished")
    alive &= ~(term | timeout)
    if not alive.any():
      break
  return finished.sum().item()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  p.add_argument("--seed", type=int, default=8642)
  p.add_argument("--envs", type=int, default=128)
  a = p.parse_args()
  cfg = load_env_cfg("Snowboard-Ride-G1", play=True)
  cfg.scene.num_envs, cfg.seed = a.envs, a.seed
  policy = Policy.load(a.checkpoint, a.device).eval()
  env = ManagerBasedRlEnv(cfg, device=a.device)
  try:
    for randomized in (False, True):
      count = evaluate(env, policy, a.seed, randomized)
      print(f"seed={a.seed} randomized={randomized} finished={count}/{a.envs}", flush=True)
  finally:
    env.close()


if __name__ == "__main__":
  main()
