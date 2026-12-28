"""Select practice starts from a full-approach simulator sweep."""

from dataclasses import dataclass

import torch

from .reference import VARIANTS

FAULTS = ("depth", "tilt", "binding", "no_landing", "rotation", "missed_grab", "short_post", "terminated", "alignment")


@dataclass
class FailureStarts:
  tricks: tuple[str, ...]
  # One row per failed (variant, trick). Columns are trick, variant, phase.
  rows: torch.Tensor

  @classmethod
  def from_sweep(cls, tricks, faults):
    k = len(tricks)
    if faults.shape != (VARIANTS * k, len(FAULTS)):
      raise ValueError("Expected one result per variant and trick")
    failed = faults.any(-1).nonzero().flatten()
    depth, tilt, binding, missed, rotation, grab, short, fell, alignment = faults[failed].unbind(-1)
    # Rotation needs the real takeoff. Never seed a partial turn for it.
    # Contact faults can originate on the approach, so replay those in full too.
    full = missed | rotation | alignment | depth | tilt | binding
    phase = torch.where(full, 0, torch.where(grab, 1, 2))
    return cls(tuple(tricks), torch.stack((failed % k, failed // k, phase), -1))

  def sample(self, pick, variant, air, frac):
    if not len(self.rows):
      return pick, variant, air, frac
    idx = torch.randint(len(self.rows), pick.shape, device=pick.device)
    trick, style, phase = self.rows[idx].unbind(-1)
    focus = torch.rand_like(frac) < 0.30
    # Start before the grab window or with time left to prepare the landing.
    when = torch.where(phase == 1, 0.05, 0.55) + torch.rand_like(frac) * 0.15
    return (torch.where(focus, trick, pick), torch.where(focus, style, variant),
            torch.where(focus, phase != 0, air), torch.where(focus & (phase != 0), when, frac))
