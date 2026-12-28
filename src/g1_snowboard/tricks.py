"""The trick pool.

A trick is a body-pose clip (reference.CLIPS) plus a whole-body rotation. The rotation is
about one axis that stays fixed during the flight, given as (spin, flip) turns:
  spin: about the slope normal, positive = counter-clockwise from above
  flip: about the across-slope axis, positive = over the nose, negative = over the tail
Both non-zero gives a tilted axis, i.e. a cork. Those need a whole number of turns
(length of the vector), or the rider lands tilted.

Names assume a regular rider (left foot forward), so frontside (fs) is a left spin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Trick:
  clip: str
  spin: float = 0.0
  flip: float = 0.0
  lane: int = 1
  """Smallest kicker (lane) with enough air for it."""

  @property
  def turns(self) -> float:
    return math.hypot(self.spin, self.flip)


def _cork(clip: str, turns: int, side: int, tilt_deg: float, lane: int) -> Trick:
  a = math.radians(tilt_deg)
  return Trick(clip, side * turns * math.cos(a), -turns * math.sin(a), lane)


STRAIGHTS = {"straight": Trick("straight")}
GRABS = {
  g: Trick(g, lane=4 if g == "tail_grab" else 3)
  for g in ("indy", "mute", "melon", "stalefish", "nose_grab", "tail_grab", "method")
}
SPINS = {
  f"{name}_{int(360 * turns)}": Trick(clip, side * turns, lane=lane)
  for name, clip, side in (("fs", "spin_left", 1), ("bs", "spin_right", -1))
  for turns, lane in ((0.5, 2), (1.0, 3), (1.5, 4), (2.0, 6))
}
GRAB_SPINS = {
  "fs_360_indy": Trick("spin_left_indy", 1.0, lane=4),
  "fs_360_mute": Trick("spin_left_mute", 1.0, lane=4),
  "fs_360_tail": Trick("spin_left_tail_grab", 1.0, lane=4),
  "fs_540_mute": Trick("spin_left_mute", 1.5, lane=5),
  "bs_360_indy": Trick("spin_right_indy", -1.0, lane=4),
  "bs_360_melon": Trick("spin_right_melon", -1.0, lane=4),
  "bs_540_indy": Trick("spin_right_indy", -1.5, lane=5),
}
# Both turn sideways like a cartwheel: a wildcat over the tail, a tamedog over the nose.
FLIPS = {
  "wildcat": Trick("flip", flip=-1.0, lane=3),
  "tamedog": Trick("front_flip", flip=1.0, lane=3),
  "wildcat_indy": Trick("flip_indy", flip=-1.0, lane=4),
}
CORKS = {
  "fs_cork_360": _cork("cork_left", 1, 1, 45, lane=4),
  "bs_cork_360": _cork("cork_right", 1, -1, 45, lane=4),
  "fs_cork_360_mute": _cork("cork_left_mute", 1, 1, 45, lane=5),
  "bs_cork_360_indy": _cork("cork_right_indy", 1, -1, 45, lane=5),
  "fs_cork_720": _cork("cork_left", 2, 1, 30, lane=6),
  "bs_cork_720": _cork("cork_right", 2, -1, 30, lane=6),
}
TRICKS: dict[str, Trick] = STRAIGHTS | GRABS | SPINS | GRAB_SPINS | FLIPS | CORKS
