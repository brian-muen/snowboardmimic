"""Optional Triton implementation. Imported only by the CUDA trainer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _returns(reward, done, value, output, steps, batch, discount, mix, complement,
             BLOCK: tl.constexpr):
  col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
  valid = col < batch
  running = tl.load(value + steps * batch + col, valid, 0.)
  for j in range(steps):
    row = (steps - j - 1) * batch + col
    bootstrap = tl.load(value + row + batch, valid, 0.)
    continuation = 1. - tl.load(done + row, valid, 0.)
    immediate = tl.load(reward + row, valid, 0.)
    running = immediate + discount * continuation * (bootstrap * complement + running * mix)
    tl.store(output + row, running, valid)


def targets(rewards, dones, values, gamma, lam):
  steps, batch = rewards.shape
  if dones.shape != rewards.shape or values.shape != (steps + 1, batch):
    raise ValueError("Expected T by B rewards and dones, and T+1 by B values")
  if not rewards.device == dones.device == values.device:
    raise ValueError("All inputs must be on the same device")
  output = torch.empty_like(rewards)
  # Match the eager scalar complement calculated in Python before FP32 rounding.
  with torch.cuda.device(rewards.device):
    _returns[(triton.cdiv(batch, 128),)](
      rewards, dones, values, output, steps, batch, gamma, lam, 1. - lam,
      BLOCK=128, enable_fp_fusion=False
    )
  return output
