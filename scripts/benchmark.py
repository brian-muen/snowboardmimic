"""Measure env steps per second. uv run python scripts/benchmark.py --envs 4096"""

import argparse
import time

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

p = argparse.ArgumentParser()
p.add_argument("--task", default="Snowboard-Ride-G1")
p.add_argument("--envs", type=int, default=256)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
p.add_argument("--snow-graph", action="store_true", help="Replay snow substeps with CUDA graphs")
a = p.parse_args()
cfg = load_env_cfg(a.task)
cfg.actions["snow"].cuda_graph = a.snow_graph
cfg.scene.num_envs = a.envs
env = ManagerBasedRlEnv(cfg, device=a.device)
env.reset()
act = lambda: 0.3 * torch.randn(a.envs, 29, device=a.device)  # noqa: E731
for _ in range(10):
  env.step(act())
t = time.time()
for _ in range(a.steps):
  _, rew, *_ = env.step(act())
rew.sum().item()
print(f"{a.envs * a.steps / (time.time() - t):.0f} env steps/s with {a.envs} envs on {a.device}")
