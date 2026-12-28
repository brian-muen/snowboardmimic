"""Reference motions: snowboard tricks fitted to videos of real riders, or your own clips.

A clip is indexed by phase, not time, so it fits any approach speed or air time:
  0..1  approach, over the last metres before the lip (1 = the lip)
  1..2  flight (1 = takeoff, 2 = touchdown)
  2..3  landing and recovery (3 = back in the riding stance)

It stores joint positions and the pelvis pose relative to the board. Whole-body rotation
is not in the clip: it comes from the commanded trick (tricks.py).

A clip is a base motion (VIDEO_FILE, or KEYFRAMES if it was not filmed), optionally with a
grab blended in during flight.
Each clip has VARIANTS versions that differ in tuck, arms, timing and grab point.

Rebuild the bundled clips after editing VIDEO_FILE, KEYFRAMES or the board:
  uv run python -m g1_snowboard.reference
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares

from .robot import (
  BOARD_BODY, HAND_RADIUS, _foot_in_board, make_spec, riding_stance, solid_half_width,
)
from .snow import BoardCfg
from .tricks import TRICKS

CLIP_FILE = Path(__file__).parent / "references.npz"
VIDEO_FILE = Path(os.environ.get("CLIP_WORK", Path(__file__).parent)) / "video_clips.npz"
"""Motions fitted to videos of real riders (tools_video/). They replace the keyframes of
the same name. Per clip: joint_pos on the phase grid and, for grabs, the phases at which
the hand leaves, arrives, lets go and is back."""
SAMPLES = 91
PHASES = np.linspace(0, 3, SAMPLES)

# Columns: phase, pelvis height above the board (m), pelvis lean towards the toes (rad),
# waist yaw (rad, positive = left), then shoulder pitch, shoulder roll (outward) and
# elbow for the left and right arm.
_STANCE = (0.746, 0.0, 0.0, 0.2, 0.6, 0.9, 0.2, 0.6, 0.9)
KEYFRAMES: dict[str, list[tuple[float, ...]]] = {
  "straight": [
    (0.0, *_STANCE),
    (0.6, 0.64, 0.15, 0.0, 0.5, 0.5, 0.9, 0.5, 0.5, 0.9),
    (1.0, 0.755, 0.05, 0.0, -0.1, 0.9, 0.6, -0.1, 0.9, 0.6),
    (1.5, 0.58, 0.25, 0.0, 0.1, 1.1, 0.5, 0.1, 1.1, 0.5),
    (2.0, 0.71, 0.1, 0.0, 0.1, 0.9, 0.6, 0.1, 0.9, 0.6),
    (2.25, 0.60, 0.2, 0.0, 0.4, 0.7, 0.8, 0.4, 0.7, 0.8),
    (3.0, *_STANCE),
  ],
  # Counter-clockwise: wind up to the right, throw to the left, arms in, then open up.
  "spin_left": [
    (0.0, *_STANCE),
    (0.6, 0.64, 0.12, -0.6, 0.5, 0.5, 0.9, 0.2, 0.9, 0.5),
    (1.0, 0.755, 0.05, 0.5, 0.2, 0.9, 0.5, 0.5, 0.5, 0.9),
    (1.5, 0.60, 0.15, 0.6, 0.5, 0.3, 1.2, 0.5, 0.3, 1.2),
    (2.0, 0.71, 0.08, 0.1, 0.1, 1.0, 0.6, 0.1, 1.0, 0.6),
    (2.25, 0.60, 0.2, 0.0, 0.4, 0.8, 0.8, 0.4, 0.8, 0.8),
    (3.0, *_STANCE),
  ],
  "flip": [
    (0.0, *_STANCE),
    (0.6, 0.62, 0.15, 0.0, 0.6, 0.4, 0.8, 0.6, 0.4, 0.8),
    (1.0, 0.755, 0.0, 0.0, -0.6, 1.2, 0.4, -0.6, 1.2, 0.4),
    (1.45, 0.54, 0.3, 0.0, -0.4, 0.3, 1.0, -0.4, 0.3, 1.0),
    (1.7, 0.56, 0.3, 0.0, -0.3, 0.4, 1.0, -0.3, 0.4, 1.0),
    (2.0, 0.71, 0.08, 0.0, 0.1, 1.0, 0.6, 0.1, 1.0, 0.6),
    (2.25, 0.58, 0.2, 0.0, 0.4, 0.8, 0.8, 0.4, 0.8, 0.8),
    (3.0, *_STANCE),
  ],
}
KEYFRAMES["front_flip"] = [
  (0.0, *_STANCE),
  (0.6, 0.63, 0.12, 0.0, 0.0, 0.9, 0.6, 0.0, 0.9, 0.6),
  (1.0, 0.755, 0.05, 0.0, -1.2, 0.7, 0.4, -1.2, 0.7, 0.4),
  (1.4, 0.55, 0.35, 0.0, 0.1, 0.25, 1.2, 0.1, 0.25, 1.2),
  (1.7, 0.57, 0.3, 0.0, 0.1, 0.3, 1.1, 0.1, 0.3, 1.1),
  *KEYFRAMES["flip"][-3:],
]
# Deeper wind-up than a flat spin, leading arm thrown up, tight tuck while tipped over.
KEYFRAMES["cork_left"] = [
  (0.0, *_STANCE),
  (0.6, 0.62, 0.18, -0.8, 0.6, 0.4, 0.9, 0.1, 1.0, 0.5),
  (1.0, 0.755, 0.0, 0.6, -0.5, 1.2, 0.5, 0.3, 0.5, 1.0),
  (1.45, 0.56, 0.28, 0.8, 0.1, 0.3, 1.2, 0.4, 0.3, 1.2),
  (1.7, 0.58, 0.25, 0.6, 0.2, 0.4, 1.1, 0.3, 0.4, 1.1),
  (2.0, 0.71, 0.08, 0.1, 0.1, 1.0, 0.6, 0.1, 1.0, 0.6),
  (2.25, 0.59, 0.2, 0.0, 0.4, 0.8, 0.8, 0.4, 0.8, 0.8),
  (3.0, *_STANCE),
]


def _mirrored(frames):
  """Swap the arms and reverse the twist."""
  return [(f[0], f[1], f[2], -f[3], *f[7:10], *f[4:7]) for f in frames]


KEYFRAMES["spin_right"] = _mirrored(KEYFRAMES["spin_left"])
KEYFRAMES["cork_right"] = _mirrored(KEYFRAMES["cork_left"])


@dataclass(frozen=True)
class Grab:
  hand: str
  edge: str
  """toe or heel edge, or tip (nose and tail)."""
  x: tuple[float, float]
  """Allowed hand position along the board, nose positive (m)."""
  knee: float | None = None
  """Bend the knees towards this angle (rad), to pull the board up behind."""


# Rider is regular: the left hand is the front hand.
GRABS = {
  "indy": Grab("right", "toe", (-0.08, 0.04)),
  "mute": Grab("left", "toe", (-0.04, 0.08)),
  "melon": Grab("left", "heel", (-0.05, 0.05)),
  "stalefish": Grab("right", "heel", (-0.05, 0.05)),
  "nose_grab": Grab("left", "tip", (0.44, 0.54)),
  "tail_grab": Grab("right", "tip", (-0.54, -0.44)),
  "method": Grab("left", "heel", (-0.05, 0.05), knee=2.1),
}
# Clip name: (base motion, grab).
CLIP_PARTS: dict[str, tuple[str, str | None]] = {
  "straight": ("straight", None),
  "spin_left": ("spin_left", None),
  "spin_right": ("spin_right", None),
  "flip": ("flip", None),
  "front_flip": ("front_flip", None),
  "cork_left": ("cork_left", None),
  "cork_right": ("cork_right", None),
  **{g: ("straight", g) for g in GRABS},
  "spin_left_indy": ("spin_left", "indy"),
  "spin_left_mute": ("spin_left", "mute"),
  "spin_left_tail_grab": ("spin_left", "tail_grab"),
  "spin_right_indy": ("spin_right", "indy"),
  "spin_right_melon": ("spin_right", "melon"),
  "flip_indy": ("flip", "indy"),
  "cork_left_mute": ("cork_left", "mute"),
  "cork_right_indy": ("cork_right", "indy"),
}
CLIPS = tuple(CLIP_PARTS)
VARIANTS = 4
CLEARANCE = 0.008
"""Gap kept between body parts (m)."""
TOUCH = 0.002
"""Gap left between a grabbing hand and the solid board (m)."""


def _edge_point(grab: Grab, x, b: BoardCfg) -> list[float]:
  """Hand centre in the board frame, with the palm against the outside of an edge.

  Tips are held on the toe side of the nose or tail, which the rider faces.
  """
  side = 1 if grab.edge == "heel" else -1
  out = solid_half_width(b, x) + HAND_RADIUS + TOUCH
  if grab.edge == "tip":
    out += 0.015  # The arm reaches a tip at a slant, so the hand's middle stays further out.
  return [float(x), side * out, float(b.rocker(np.array(x))) + b.thickness]


def _vary(frames, rng):
  """Change tuck depth, twist, arms and flight timing; keep the stance at both ends."""
  tuck, lean, twist = rng.uniform(-0.03, 0.03), rng.uniform(-0.06, 0.06), rng.uniform(0.75, 1.25)
  shift, arms = rng.uniform(-0.06, 0.06), rng.uniform(-0.2, 0.2, 6)
  out = [frames[0]]
  for f in frames[1:-1]:
    crouched = f[1] < 0.7
    out.append((
      f[0] + (shift if 1 < f[0] < 2 else 0.0),
      f[1] + (tuck if crouched else 0.0), f[2] + lean, f[3] * twist,
      *(np.array(f[4:]) + arms),
    ))
  return [*out, frames[-1]]


def _grab_weight(times) -> np.ndarray:
  """0 = base motion, 1 = holding the board. Smooth in between."""
  a, b, c, d = times
  up, down = np.clip((PHASES - a) / (b - a), 0, 1), np.clip((d - PHASES) / (d - c), 0, 1)
  w = np.minimum(up, down)
  return w * w * (3 - 2 * w)


def _interpolate(frames) -> np.ndarray:
  """Smooth monotone interpolation between keyframes."""
  from scipy.interpolate import PchipInterpolator

  k = np.array(frames)
  return PchipInterpolator(k[:, 0], k[:, 1:])(PHASES)


def solve_clip(frames, board: BoardCfg = BoardCfg()):
  """Turn keyframes into joint positions that keep both feet in the bindings.

  Legs are solved so that the board stays under the centre of mass. Returns joint
  positions (S, J), pelvis position and wxyz quaternion in the board frame, and the
  worst binding error in metres.
  """
  model = make_spec(board).compile()
  data = mujoco.MjData(model)
  adr = lambda name: model.joint(name).qposadr[0]  # noqa: E731
  legs = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
  names = [f"{side}_{j}_joint" for side in ("left", "right") for j in legs]
  leg = np.array([adr(n) for n in names])
  lo, hi = np.array([model.joint(n).range for n in names]).T
  pad = 0.05 * (hi - lo)
  lo, hi = lo + pad, hi - pad
  bid, rid = model.body(BOARD_BODY).id, model.body("right_ankle_roll_link").id
  rpos, rmat = _foot_in_board("right", board)
  stance, _, _ = riding_stance(board)
  for name, value in stance.items():
    data.qpos[adr(name)] = value
  # Neutral pelvis: facing the toe edge (-y of the board).
  facing = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])

  joints, positions, quats, worst = [], [], [], 0.0
  q = data.qpos[leg].copy()
  for height, lean, twist, *arms in _interpolate(frames):
    data.qpos[adr("waist_yaw_joint")] = twist
    for side, sign, (pitch, roll, elbow) in (("left", 1, arms[:3]), ("right", -1, arms[3:])):
      data.qpos[adr(f"{side}_shoulder_pitch_joint")] = pitch
      data.qpos[adr(f"{side}_shoulder_roll_joint")] = sign * roll
      data.qpos[adr(f"{side}_elbow_joint")] = elbow
    c, s = np.cos(lean), np.sin(lean)
    target = facing @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def residual(x, q0=q.copy(), target=target, height=height):
      data.qpos[leg] = x
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)
      bmat, bpos = data.xmat[bid].reshape(3, 3), data.xpos[bid]
      pelvis = bmat.T @ (data.qpos[:3] - bpos)
      com = bmat.T @ (data.subtree_com[0] - bpos)
      return np.concatenate([
        100 * (bmat.T @ (data.xpos[rid] - bpos) - rpos),
        30 * (bmat.T @ data.xmat[rid].reshape(3, 3) - rmat).ravel(),
        3 * (bmat.T - target).ravel(), 5 * com[:2], [5 * (pelvis[2] - height)],
        0.01 * (x - q0),
      ])

    q = least_squares(residual, np.clip(q, lo, hi), bounds=(lo, hi)).x
    r = residual(q)
    worst = max(worst, np.abs(r[:3]).max() / 100, np.abs(r[3:12]).max() / 30 * 0.1)
    bmat, bpos = data.xmat[bid].reshape(3, 3), data.xpos[bid]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, bmat.T.ravel())
    joints.append(data.qpos[7:].copy())
    positions.append(bmat.T @ (data.qpos[:3] - bpos))
    quats.append(quat)
  return np.array(joints), np.array(positions), np.array(quats), worst


class _Body:
  """Kinematics of the strapped-in robot, for grab poses."""

  def __init__(self, board: BoardCfg):
    self.board, self.model = board, make_spec(board).compile()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.names = [m.joint(i).name for i in range(1, m.njnt)]
    lo, hi = m.jnt_range[1:].T
    pad = 0.05 * (hi - lo)
    self.lo, self.hi = lo + pad, hi - pad
    self.bid, self.rid = m.body(BOARD_BODY).id, m.body("right_ankle_roll_link").id
    self.rpos, self.rmat = _foot_in_board("right", board)
    # Report near-contacts too, so clearance() changes smoothly.
    m.geom_margin[:] = 2 * CLEARANCE
    m.pair_margin[:] = 2 * CLEARANCE
    # Hands may touch the board. Everything else keeps its distance.
    solid = [m.geom(i).name.endswith("_solid") for i in range(m.ngeom)]
    self.clearance = np.where(solid, TOUCH, CLEARANCE)

  def pose(self, q):
    self.data.qpos[7:] = q
    mujoco.mj_kinematics(self.model, self.data)
    return self.data.xpos[self.bid], self.data.xmat[self.bid].reshape(3, 3)

  def binding_error(self):
    p, R = self.data.xpos[self.bid], self.data.xmat[self.bid].reshape(3, 3)
    d = self.data
    return R.T @ (d.xpos[self.rid] - p) - self.rpos, (
      R.T @ d.xmat[self.rid].reshape(3, 3) - self.rmat).ravel()

  def hand(self, side: str):
    p, R = self.data.xpos[self.bid], self.data.xmat[self.bid].reshape(3, 3)
    return R.T @ (self.data.geom(f"{side}_hand_collision").xpos - p)

  def pelvis(self):
    p, R = self.data.xpos[self.bid], self.data.xmat[self.bid].reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.T.ravel())
    return R.T @ (self.data.qpos[:3] - p), quat

  def crowding(self):
    """Per geom, how far it is inside the wanted clearance (m). Call after pose()."""
    mujoco.mj_collision(self.model, self.data)
    out = np.zeros(self.model.ngeom)
    for c in self.data.contact:
      out[c.geom] = np.maximum(out[c.geom], self.clearance[c.geom] - c.dist)
    return out

  def overlap(self, q) -> float:
    """Deepest self-collision (m)."""
    self.pose(q)
    return max((self.crowding() - self.clearance).max(), 0.0)


@lru_cache
def _body(board: BoardCfg) -> _Body:
  return _Body(board)


def solve_grab(grab: Grab, q_base, board: BoardCfg = BoardCfg(), seed: int = 0):
  """Whole-body pose near q_base with one hand on the board and both feet strapped in."""
  body, b = _body(board), board
  rng = np.random.default_rng(seed)
  goal = q_base.copy()
  if grab.knee is not None:
    for i, n in enumerate(body.names):
      if "knee" in n:
        goal[i] = grab.knee
      elif "hip_pitch" in n:
        goal[i] = 0.0
  # The free arm keeps its base pose; everything else may move.
  weight = np.array([
    0.05 if grab.hand in n or not any(k in n for k in ("shoulder", "elbow", "wrist")) else 0.5
    for n in body.names])
  weight[[i for i, n in enumerate(body.names) if "wrist" in n]] = 0.2
  if grab.knee is not None:
    weight[[i for i, n in enumerate(body.names) if "knee" in n]] = 0.4
  x_goal = rng.uniform(*grab.x) if seed else np.mean(grab.x)

  def residual(z):
    q, x = z[:-1], z[-1]
    body.pose(q)
    pos, rot = body.binding_error()
    target = _edge_point(grab, x, b)
    return np.concatenate([
      100 * pos, 30 * rot, 30 * (body.hand(grab.hand) - target), weight * (q - goal),
      [2 * (x - x_goal)], 60 * body.crowding()])

  best = None
  lo, hi = np.r_[body.lo, grab.x[0]], np.r_[body.hi, grab.x[1]]
  for k in range(6):
    start = np.clip(goal + rng.normal(0, 0.2 * (k > 0), len(goal)), body.lo, body.hi)
    sol = least_squares(residual, np.r_[start, x_goal], bounds=(lo, hi), max_nfev=100)
    reach = np.abs(residual(sol.x)[:15]).max() / 30
    score = sol.cost + 50 * max(body.overlap(sol.x[:-1]) - 0.004, 0) + 100 * max(reach - 1e-3, 0)
    if best is None or score < best[0]:
      best = score, sol.x[:-1]
  return best[1]


def _settle(goals, hold, board: BoardCfg, touch=None):
  """Closest motion to goals with both feet strapped in and no self-collision.

  Frames marked in hold are kept as they are. touch = (hand, point on the board, weight
  per frame) also keeps a hand on the board.
  """
  body = _body(board)
  out, positions, quats = [], [], []
  # Two sweeps: the first finds where limbs must move aside, the second smooths that
  # over time and solves again.
  for sweep in range(2):
    out = []
    for i, goal in enumerate(goals):
      if hold[i]:
        out.append(goal)
        continue

      # Starting from the goal plus the last correction keeps the motion continuous.
      start = goal + (0.8 * (out[-1] - goals[i - 1]) if i else 0.0)

      def residual(q, goal=goal, i=i, near=start):
        body.pose(q)
        pos, rot = body.binding_error()
        extra = [] if touch is None else 30 * touch[2][i] * (body.hand(touch[0]) - touch[1])
        return np.concatenate([
          100 * pos, 30 * rot, 0.2 * (q - goal), 0.3 * (q - near), 60 * body.crowding(), extra])

      out.append(least_squares(
        residual, np.clip(start, body.lo, body.hi), bounds=(body.lo, body.hi),
        max_nfev=60).x)
    if sweep == 0:
      fix = np.array(out) - goals
      kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
      padded = np.pad(fix, ((6, 6), (0, 0)), mode="edge")
      fix = np.stack([np.convolve(c, kernel / kernel.sum(), "valid") for c in padded.T], 1)
      goals = np.where(hold[:, None], goals, goals + fix)
  for q in out:
    body.pose(q)
    pos, quat = body.pelvis()
    positions.append(pos), quats.append(quat)
  return np.array(out), np.array(positions), np.array(quats)


def _grab_point(grab: Grab, near, board: BoardCfg):
  """The point on the grab's edge closest to a hand position."""
  x = float(np.clip(near[0], *grab.x))
  return np.array(_edge_point(grab, x, board))


def add_grab(joints, grab: Grab, times, board: BoardCfg = BoardCfg(), seed: int = 0, pose=None):
  """Blend a grab into a solved clip. pose is the whole-body grab pose, if known.

  Returns joints, pelvis positions and quaternions, grab weight and the hand's position
  on the board.
  """
  body, w = _body(board), _grab_weight(times)
  if pose is None:
    pose = solve_grab(grab, joints[np.argmin(np.abs(PHASES - 1.5))], board, seed)
  body.pose(pose)
  point = _grab_point(grab, body.hand(grab.hand), board)
  goals = (1 - w[:, None]) * joints + w[:, None] * pose
  return *_settle(goals, np.zeros(SAMPLES, bool), board, (grab.hand, point, w**4)), w, point


def _vary_video(q, rng):
  """Change timing, size of the movements and arms, keeping both ends of the clip."""
  middle = np.interp(PHASES, [0, 0.5, 2.5, 3], [0, 1, 1, 0])[:, None]
  shift = rng.uniform(-0.06, 0.06) * np.interp(PHASES, [0.9, 1.2, 1.8, 2.1], [0, 1, 1, 0])
  q = np.stack([np.interp(PHASES + shift, PHASES, c) for c in q.T], 1)
  size = rng.uniform(0.88, 1.08)
  arms = np.array([any(k in n for k in ("shoulder", "elbow")) for n in _body(BoardCfg()).names])
  return q + middle * ((size - 1) * (q - q.mean(0)) + rng.uniform(-0.15, 0.15, len(arms)) * arms)


def _video(name: str):
  """(joint positions, grab phases or None) of a motion fitted to video, or None."""
  if not VIDEO_FILE.exists():
    return None
  d = np.load(VIDEO_FILE)
  if f"{name}/joint_pos" not in d:
    return None
  order = [list(d["joint_names"]).index(n) for n in _body(BoardCfg()).names]
  return d[f"{name}/joint_pos"][:, order], d[f"{name}/grab"] if f"{name}/grab" in d else None


AIR_TIME = {1: 0.33, 2: 0.51, 3: 0.69, 4: 0.87, 5: 1.05, 6: 1.4}
"""Seconds of flight per lane at 7.5 m/s."""
APPROACH_TIME, LANDING_TIME = 0.67, 0.8

SPEED_LIMITS = (
  (("shoulder", "elbow", "wrist_roll"), 37.0), (("hip_pitch", "hip_yaw", "waist_yaw"), 32.0),
  (("wrist",), 22.0), (("ankle", "waist_roll", "waist_pitch"), 37.0), (("hip_roll", "knee"), 20.0),
)
"""No-load motor speeds (rad/s) from mjlab's G1. Staying below them does not prove that a
loaded joint can follow."""


def speed_limit(joint: str) -> float:
  return next(v for keys, v in SPEED_LIMITS if any(k in joint for k in keys))


def speed_use(q, names, clip: str) -> np.ndarray:
  """Joint speeds of a clip as a share of each motor's limit, on its smallest jump."""
  lanes = [t.lane for t in TRICKS.values() if t.clip == clip]
  middle = (PHASES[1:] + PHASES[:-1]) / 2
  air = AIR_TIME[min(lanes, default=4)]
  seconds = np.select([middle < 1, middle < 2], [APPROACH_TIME, air], LANDING_TIME)
  speed = np.abs(np.diff(q, axis=-2)) / (PHASES[1] - PHASES[0]) / seconds[:, None]
  return speed / np.array([speed_limit(n) for n in names])


def _slow_down(q, clip, most: float = 0.8):
  """Spread out only the movements that come close to a motor's limit."""
  q, names = q.copy(), _body(BoardCfg()).names
  for _ in range(400):
    fast = speed_use(q, names, clip).max(1) > most
    if not fast.any():
      break
    near = np.convolve(np.r_[fast, False] | np.r_[False, fast], np.ones(7), "same") > 0
    near[[0, -1]] = False
    blur = q.copy()
    blur[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
    q[near] = blur[near]
  return q


def _solve(job):
  """Worker: one variant of one clip."""
  clip, variant = job
  board = BoardCfg()
  base, grab = CLIP_PARTS[clip]
  # Seeded by the base, so a grab trick shares its base motion's variation.
  rng = np.random.default_rng([variant, *base.encode()])
  whole = _video(clip) if grab else None
  if whole is not None:
    # The entire trick, grab included, was filmed.
    q, times = whole
    q = q if variant == 0 else _vary_video(q, rng)
    jitter = np.zeros(4) if variant == 0 else rng.uniform(-0.03, 0.03, 4)
    q = _slow_down(q, clip)
    w = _grab_weight(times + jitter)
    body = _body(board)
    body.pose(q[np.argmin(np.abs(PHASES - times[1:3].mean()))])
    near = body.hand(GRABS[grab].hand) + [0 if variant == 0 else rng.uniform(-0.03, 0.03), 0, 0]
    point = _grab_point(GRABS[grab], near, board)
    touch = GRABS[grab].hand, point, w**4
    out = _settle(q, np.zeros(SAMPLES, bool), board, touch)
    for _ in range(3):
      # Reaching for the board can speed up a leg; smooth that and settle again.
      if speed_use(out[0], body.names, clip).max() < 0.85:
        break
      out = _settle(_slow_down(out[0], clip, 0.7), np.zeros(SAMPLES, bool), board, touch)
    return clip, variant, (*out, w, point)
  filmed = _video(base)
  if filmed is not None:
    q = filmed[0] if variant == 0 else _vary_video(filmed[0], rng)
  else:
    frames = KEYFRAMES[base] if variant == 0 else _vary(KEYFRAMES[base], rng)
    q, _, _, err = solve_clip(frames)
    if err > 2e-3:
      raise RuntimeError(f"{base}: a foot leaves its binding by {1000 * err:.1f} mm")
  q = _slow_down(q, clip)
  if grab is None:
    return clip, variant, (
      *_settle(q, np.zeros(SAMPLES, bool), board), np.zeros(SAMPLES), np.zeros(3))
  jitter = np.zeros(4) if variant == 0 else rng.uniform(-0.04, 0.04, 4)
  pose, filmed = None, _video(grab)
  if filmed is not None:
    pose = filmed[0][np.argmin(np.abs(PHASES - filmed[1][1:3].mean()))]
  times = np.array([1.08, 1.38, 1.62, 1.92]) + jitter
  return clip, variant, add_grab(q, GRABS[grab], times, seed=variant, pose=pose)


FIELDS = ("joint_pos", "pelvis_pos", "pelvis_quat", "grab_weight", "grab_point")


def same_sign(quat: np.ndarray) -> np.ndarray:
  """Flip quaternion signs along a (..., T, 4) clip so that neighbours agree.

  q and -q are the same rotation, but blending one into the other passes through
  unrelated rotations.
  """
  turned = (quat[..., 1:, :] * quat[..., :-1, :]).sum(-1) < 0
  sign = np.where(np.cumsum(turned, -1) % 2, -1.0, 1.0)
  return np.concatenate([quat[..., :1, :], quat[..., 1:, :] * sign[..., None]], -2)


def build(path: Path = CLIP_FILE, clips=CLIPS) -> None:
  """Solve clips and write them. Clips left out keep their stored arrays."""
  solved = {c: [None] * VARIANTS for c in clips}
  with ProcessPoolExecutor() as pool:
    for clip, variant, arrays in pool.map(_solve, [(c, v) for c in clips for v in range(VARIANTS)]):
      solved[clip][variant] = arrays
  body = _body(BoardCfg())
  out = {} if set(clips) == set(CLIPS) else dict(np.load(path))
  out["joint_names"] = np.array(body.names)
  for clip in clips:
    for field, arrays in zip(FIELDS, zip(*solved[clip], strict=True), strict=True):
      out[f"{clip}/{field}"] = np.stack(arrays)
    out[f"{clip}/pelvis_quat"] = same_sign(out[f"{clip}/pelvis_quat"])
    q = out[f"{clip}/joint_pos"]
    speed = np.abs(np.diff(q, axis=1)).max() / (PHASES[1] - PHASES[0])
    overlap = max(body.overlap(x) for x in q.reshape(-1, q.shape[-1]))
    binding = 0.0
    for x in q.reshape(-1, q.shape[-1]):
      body.pose(x)
      binding = max(binding, np.abs(body.binding_error()[0]).max())
    print(f"{clip:20s} fastest joint {speed:4.1f} rad/phase, binding error {1000 * binding:.1f} mm, "
          f"self-overlap {1000 * overlap:.1f} mm", flush=True)
  np.savez_compressed(path, **out)
  print("wrote", path)


def retime(joint_pos: np.ndarray, start: int, takeoff: int, landing: int, end: int):
  """Resample a (T, J) clip to the phase grid, given its key frame indices."""
  if not 0 <= start < takeoff < landing < end <= len(joint_pos) - 1:
    raise ValueError("need 0 <= start < takeoff < landing < end < number of frames")
  frames = np.interp(PHASES, [0, 1, 2, 3], [start, takeoff, landing, end])
  t = np.arange(len(joint_pos))
  return np.stack([np.interp(frames, t, joint_pos[:, j]) for j in range(joint_pos.shape[1])], 1)


class ReferenceLibrary:
  """Clips on the torch device, in the robot's joint order.

  Tables are indexed by row = clip * VARIANTS + variant.
  """

  def __init__(self, joint_names, device: str, overrides: dict[str, str] | None = None):
    d = np.load(CLIP_FILE)
    order = [list(d["joint_names"]).index(n) for n in joint_names]
    q = {c: d[f"{c}/joint_pos"][..., order] for c in CLIPS}
    reset = q.copy()
    grab = {c: d[f"{c}/grab_weight"] for c in CLIPS}
    for clip, file in (overrides or {}).items():
      if clip not in CLIPS:
        raise ValueError(f"Unknown clip {clip!r}; choose from {CLIPS}")
      u = np.load(file)
      names = [str(n) for n in u["joint_names"]]
      keys = [int(u[k]) for k in ("start", "takeoff", "landing", "end")]
      mine = retime(u["joint_pos"], *keys)[:, [names.index(n) for n in joint_names]]
      q[clip] = np.repeat(mine[None], VARIANTS, 0)
    t = lambda x: torch.tensor(np.concatenate(x), dtype=torch.float, device=device)  # noqa: E731
    self.joint_pos = t([q[c] for c in CLIPS])
    # Reset poses always use bundled clips, whose feet are exactly in the bindings.
    self.reset_joint_pos = t([reset[c] for c in CLIPS])
    self.pelvis_pos = t([d[f"{c}/pelvis_pos"] for c in CLIPS])
    self.pelvis_quat = t([d[f"{c}/pelvis_quat"] for c in CLIPS])
    self.grab_weight = t([grab[c] for c in CLIPS])[..., None]
    self.grab_point = t([d[f"{c}/grab_point"] for c in CLIPS])
    """Hand position while grabbing, in the board frame."""
    hands = [GRABS[g].hand if g else None for _, g in CLIP_PARTS.values()]
    hand = torch.tensor([{None: -1, "left": 0, "right": 1}[h] for h in hands], device=device)
    self.grab_hand = hand.repeat_interleave(VARIANTS)
    """0 = left, 1 = right, -1 = no grab."""

  def sample(self, table: torch.Tensor, row: torch.Tensor, phase: torch.Tensor):
    f = (phase.clamp(0, 3) / 3 * (SAMPLES - 1))
    i = f.floor().long().clamp(max=SAMPLES - 2)
    w = (f - i)[:, None]
    return (1 - w) * table[row, i] + w * table[row, i + 1]


if __name__ == "__main__":
  build()
