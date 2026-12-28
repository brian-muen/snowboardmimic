"""Hill shape: smooth, consistent, and the big air landing does what it is for."""

import math

import pytest
import torch

from g1_snowboard.park import Park, ParkCfg

PARK = Park(ParkCfg())
BIG = 6


def test_gradients_match_heights_on_every_lane():
  x = torch.linspace(0, 70, 1401, dtype=torch.float64)
  for lane in range(PARK.cfg.num_lanes):
    y = PARK.lane_y(torch.tensor(lane)).expand(x.shape).double()
    # Away from the kicker's vertical back wall.
    ok = (x - PARK.cfg.lip_x - 0.12).abs() > 0.3
    slope = PARK.height_grad(x, y)[1]
    numeric = (PARK.height(x + 1e-4, y) - PARK.height(x - 1e-4, y)) / 2e-4
    corner = (x - (PARK.cfg.lip_x - PARK.cfg.kicker_lengths[lane])).abs() < 1e-3
    assert (slope - numeric)[ok & ~corner].abs().max() < 1e-3


def test_only_the_big_air_lane_is_steeper():
  x = torch.full((7,), PARK.cfg.lip_x + 8)
  slope = PARK.base(x, torch.arange(7))[1]
  degrees = -torch.atan(slope) * 180 / math.pi
  assert torch.allclose(degrees, torch.tensor([18.0] * 6 + [35.0]), atol=0.01)


@pytest.mark.parametrize("speed", [6.0, 7.0, 8.5])
def test_big_air_flies_longer_for_a_similar_hit(speed):
  def jump(lane):
    v, lane = torch.tensor([speed]), torch.tensor([lane])
    _, vz, t = PARK.flight(v, lane)
    slope = PARK.base(PARK.cfg.lip_x + v * t, lane)[1]
    into_snow = -(vz - 9.81 * t - v * slope) / torch.sqrt(1 + slope**2)
    return t.item(), into_snow.item()

  (t5, hit5), (t6, hit6) = jump(5), jump(BIG)
  print(speed, "lane 5", round(t5, 2), round(hit5, 2), "big air", round(t6, 2), round(hit6, 2))
  assert t6 > 1.25 * t5
  assert hit6 < 1.15 * hit5


def test_big_air_lands_on_the_steep_part():
  c = PARK.cfg
  for speed in (6.0, 9.0):
    v = torch.tensor([speed])
    x = c.lip_x + v * PARK.flight(v, torch.tensor([BIG]))[2]
    assert c.lip_x + c.landing_blend < x < c.lip_x + c.landing_length + 2
