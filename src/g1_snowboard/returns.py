"""Detached critic targets for time-major world-model rollouts."""

import torch


def lambda_returns(rewards, dones, values, gamma, lam, *, fused=False):
  if fused and rewards.is_cuda and all(
    x.dtype == torch.float32 and x.is_contiguous() for x in (rewards, dones, values)
  ):
    from .returns_cuda import targets
    return targets(rewards, dones, values, gamma, lam)

  target = values[-1]
  result = []
  for t in reversed(range(len(rewards))):
    ahead = (1 - lam) * values[t + 1] + lam * target
    target = rewards[t] + gamma * (1 - dones[t]) * ahead
    result.append(target)
  return torch.stack(result[::-1])
