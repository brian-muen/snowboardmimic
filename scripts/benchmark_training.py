"""Time a production-size Freestyle training iteration on CUDA, excluding compilation."""

import argparse
import math
import statistics
import time

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from g1_snowboard.returns import lambda_returns
from g1_snowboard.wm_trainer import Trainer, TrainCfg


def timed(fn):
  torch.cuda.synchronize()
  start = time.perf_counter()
  result = fn()
  torch.cuda.synchronize()
  return time.perf_counter() - start, result


def benchmark(args):
  torch.manual_seed(0)
  torch.set_float32_matmul_precision("high")
  cfg = load_env_cfg("Snowboard-Freestyle-G1")
  cfg.scene.num_envs, cfg.seed = 4096, 0
  cfg.actions["snow"].cuda_graph = args.fast
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  try:
    settings = TrainCfg(horizon=48, warmup_iterations=0, compile=True, fused_returns=args.fast)
    trainer = Trainer(env, settings, 30000)
    if args.checkpoint:
      trainer.load(args.checkpoint)
    trainer.collect(10)
    samples = []
    for _ in range(3):
      elapsed, _ = timed(lambda: trainer.collect(10))
      samples.append(elapsed / 10)
    print(f"fast={args.fast} collect_ms={statistics.median(samples)*1e3:.2f}", flush=True)
    r = torch.randn(48, 4096, device=env.device)
    d = (torch.rand_like(r) < .05).float()
    v = torch.randn(49, 4096, device=env.device)

    def targets():
      return lambda_returns(r, d, v, settings.gamma, settings.lam, fused=args.fast)

    targets()
    elapsed, _ = timed(lambda: [targets() for _ in range(100)])
    print(f"fast={args.fast} returns_ms={elapsed*10:.4f}", flush=True)
    if args.collect_only:
      return
    for _ in range(2):
      trainer.iterate()
    samples = []
    for _ in range(args.steps):
      elapsed, logs = timed(trainer.iterate)
      assert all(map(math.isfinite, logs.values())) and trainer.skipped == 0
      samples.append(elapsed)
      print(f"fast={args.fast} iteration_s={elapsed:.4f}", flush=True)
    print(f"fast={args.fast} median_s={statistics.median(samples):.4f}", flush=True)
  finally:
    env.close()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--fast", action="store_true")
  parser.add_argument("--checkpoint")
  parser.add_argument("--steps", type=int, default=7)
  parser.add_argument("--collect-only", action="store_true")
  benchmark(parser.parse_args())
