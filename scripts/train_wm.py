"""Train with the world-model method.

uv run python scripts/train_wm.py --task Snowboard-Ride-G1 --out logs/ride
uv run python scripts/train_wm.py --task Snowboard-Jump-G1 --resume logs/ride/model_final.pt --out logs/jump
"""

import argparse
import hashlib
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from g1_snowboard.reference import CLIP_FILE
from g1_snowboard.wm_trainer import TrainCfg, Trainer, default_horizon


def main():
  p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  p.add_argument("--task", default="Snowboard-Ride-G1")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--resume", help="start from this checkpoint (any task)")
  p.add_argument("--iterations", type=int, default=10_000)
  p.add_argument("--minutes", type=float, help="stop after this long")
  p.add_argument("--envs", type=int, default=4096)
  p.add_argument("--reference-sha256", help="require the exact reference archive checked in preflight")
  p.add_argument("--dr", action=argparse.BooleanOptionalAction, default=True,
                 help="randomize snow friction, lateral grip and drag per episode")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  p.add_argument("--horizon", type=int, default=None,
                 help="imagination steps (default: 32 for Ride, 48 for trick tasks)")
  p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                 help="use torch.compile (default: on for CUDA, off for CPU)")
  for name in ("updates", "collect_steps", "warmup_iterations"):
    p.add_argument(f"--{name.replace('_', '-')}", type=int, default=getattr(TrainCfg, name))
  p.add_argument("--lr", type=float, default=TrainCfg.lr)
  p.add_argument("--snow-graph", action="store_true", help="Replay snow substeps with CUDA graphs")
  p.add_argument("--fused-returns", action="store_true", help="Compute critic targets in Triton")
  p.add_argument("--failure-directed", action="store_true",
                 help="Target failed Freestyle variants with a simulator sweep every 200 iterations")
  p.add_argument("--air-smoothness", type=float,
                 help="Penalty weight on action changes in flight (default: the task's)")
  a = p.parse_args()
  if a.failure_directed and a.task != "Snowboard-Freestyle-G1":
    p.error("--failure-directed requires Snowboard-Freestyle-G1")
  digest = hashlib.sha256(Path(CLIP_FILE).read_bytes()).hexdigest()
  if a.reference_sha256 and a.reference_sha256 != digest:
    p.error(f"Reference archive differs from preflight. Found {digest}")
  print(f"References SHA256 {digest}, DR {a.dr}, seed {a.seed}", flush=True)
  torch.manual_seed(a.seed)
  torch.set_float32_matmul_precision("high")
  env_cfg = load_env_cfg(a.task)
  env_cfg.actions["snow"].cuda_graph = a.snow_graph
  if a.air_smoothness is not None:
    env_cfg.rewards["air_smoothness"].weight = -a.air_smoothness
  env_cfg.scene.num_envs, env_cfg.seed = a.envs, a.seed
  env_cfg.actions["snow"].randomize_physics = a.dr
  horizon = a.horizon if a.horizon is not None else default_horizon(a.task)
  do_compile = torch.device(a.device).type == "cuda" if a.compile is None else a.compile
  cfg = TrainCfg(horizon=horizon, updates=a.updates, collect_steps=a.collect_steps,
                 warmup_iterations=a.warmup_iterations, lr=a.lr, compile=do_compile,
                 fused_returns=a.fused_returns, failure_directed=a.failure_directed)
  trainer = Trainer(ManagerBasedRlEnv(env_cfg, device=a.device), cfg, a.iterations)
  if a.resume:
    trainer.load(a.resume)
  trainer.train(a.out, a.minutes)


if __name__ == "__main__":
  main()
