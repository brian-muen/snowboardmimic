import pytest
import torch

from g1_snowboard.focus import FAULTS, FailureStarts
from g1_snowboard.reference import VARIANTS


def test_failed_variant_and_phase():
  faults = torch.zeros(2 * VARIANTS, len(FAULTS), dtype=torch.bool)
  faults[1, FAULTS.index("missed_grab")] = True
  faults[2, FAULTS.index("short_post")] = True
  faults[5, FAULTS.index("rotation")] = True
  faults[5, FAULTS.index("missed_grab")] = True
  faults[6, FAULTS.index("depth")] = True
  bank = FailureStarts.from_sweep(("a", "b"), faults)
  assert bank.rows.tolist() == [[1, 0, 1], [0, 1, 2], [1, 2, 0], [0, 3, 0]]
  torch.manual_seed(72)
  idx = torch.full((10000,), -1)
  trick, variant, air, frac = bank.sample(idx, idx, idx.bool(), idx.float())
  assert 2700 < (trick >= 0).sum() < 3300
  assert (air == (variant < 2)).all()
  assert (trick[variant >= 0] == 1 - variant[variant >= 0] % 2).all()
  assert ((frac[variant == 0] >= .05) & (frac[variant == 0] <= .20)).all()
  assert ((frac[variant == 1] >= .55) & (frac[variant == 1] <= .70)).all()
  assert (frac[variant < 0] == -1).all()


def test_clean_sweep_falls_back():
  faults = torch.zeros(VARIANTS, len(FAULTS), dtype=torch.bool)
  bank = FailureStarts.from_sweep(("a",), faults)
  original = (torch.arange(8),) * 4
  assert bank.sample(*original) == original
  with pytest.raises(ValueError):
    FailureStarts.from_sweep(("a",), faults[:-1])


def test_sideways_landing_restarts_from_approach():
  faults = torch.zeros(VARIANTS, len(FAULTS), dtype=torch.bool)
  faults[0, FAULTS.index("alignment")] = True
  assert FailureStarts.from_sweep(("a",), faults).rows.tolist() == [[0, 0, 0]]
