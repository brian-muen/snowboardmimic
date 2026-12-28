"""Compare optimized paths against the original operations on identical inputs."""

import copy

import pytest
import torch

from g1_snowboard.returns import lambda_returns


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("steps,batch", [(1, 7), (48, 4096), (32, 257)])
def test_targets(steps, batch, device):
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("requires CUDA")
  torch.manual_seed(37)
  r = torch.randn(steps, batch, device=device)
  d = (torch.rand_like(r) < .07).float()
  d[:, 0] = 1
  d[:, 1] = 0
  v = torch.randn(steps + 1, batch, device=device)
  expected = lambda_returns(r, d, v, .99, .95)
  actual = lambda_returns(r, d, v, .99, .95, fused=True)
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  torch.testing.assert_close(actual[:, 0], r[:, 0])
  if device == "cuda":
    from g1_snowboard.returns_cuda import targets
    torch.testing.assert_close(targets(r, d, v, .99, .95), actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_snow_graph():
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg
  from g1_snowboard.mdp import snow

  cfg = load_env_cfg("Snowboard-Freestyle-G1")
  cfg.scene.num_envs, cfg.seed = 128, 17
  cfg.actions["snow"].cuda_graph = True
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  try:
    env.reset()
    s = snow(env)
    for i in range(5):
      if i == 3:
        env.reset()
      env.step(torch.randn(128, 29, device=env.device) * .2)
      assert s._snow_graph is not None
      env.sim.forward()
      reference = copy.copy(s)
      reference._write_wrench(reference._apply_snow())
      data = env.scene["robot"].data
      wrench = data.body_external_wrench.clone()
      data.data.xfrc_applied.zero_()
      s._write_wrench(s._replay_snow())
      torch.testing.assert_close(data.body_external_wrench, wrench, rtol=0, atol=0)
      for key in s._tracked:
        torch.testing.assert_close(getattr(s, key), getattr(reference, key), rtol=0, atol=0)
  finally:
    env.close()
