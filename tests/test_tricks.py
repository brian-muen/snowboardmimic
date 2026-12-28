"""The trick pool: poses are physically possible and the env runs every trick."""

import math

import mjlab.tasks  # noqa: F401
import mujoco
import numpy as np
import pytest
import torch
from test_env import make

from g1_snowboard import mdp
from g1_snowboard.mdp import snow, trick_quat
from g1_snowboard.reference import CLIP_FILE, CLIP_PARTS, CLIPS, GRABS, VARIANTS, same_sign, speed_use
from g1_snowboard.robot import _foot_in_board, make_spec
from g1_snowboard.snow import BoardCfg, rotate
from g1_snowboard.tricks import TRICKS



def test_clips_are_possible_poses():
  model = make_spec().compile()
  data, d = mujoco.MjData(model), np.load(CLIP_FILE)
  pos, _ = _foot_in_board("right", BoardCfg())
  lo, hi = model.jnt_range[1:].T
  for clip in CLIPS:
    q = d[f"{clip}/joint_pos"]
    assert q.shape[0] == VARIANTS
    assert (q > lo).all() and (q < hi).all(), clip
    for x in q[:, ::2].reshape(-1, 29):
      data.qpos[7:] = x
      mujoco.mj_forward(model, data)
      board = data.body("board")
      foot = board.xmat.reshape(3, 3).T @ (data.body("right_ankle_roll_link").xpos - board.xpos)
      assert np.abs(foot - pos).max() < 1e-3, clip
      assert min((c.dist for c in data.contact), default=0) > -2e-3, clip


def test_variants_differ():
  d = np.load(CLIP_FILE)
  for clip in CLIPS:
    q = d[f"{clip}/joint_pos"]
    for i in range(VARIANTS):
      for j in range(i):
        assert np.abs(q[i] - q[j]).max() > 0.1, clip


def test_pelvis_rotations_blend_without_sign_flips():
  """Mid-air starts interpolate these, so neighbours must be on the same side."""
  d = np.load(CLIP_FILE)
  for clip in CLIPS:
    q = d[f"{clip}/pelvis_quat"]
    assert ((q[:, 1:] * q[:, :-1]).sum(-1) > 0).all(), clip
  flipped = q.copy()
  flipped[:, 30:45] *= -1
  np.testing.assert_array_equal(same_sign(flipped), q)


def test_joint_speeds_are_within_the_motors():
  """A screen against each motor's no-load speed, not proof that it can follow under load."""
  d = np.load(CLIP_FILE)
  for clip in CLIPS:
    use = speed_use(d[f"{clip}/joint_pos"], list(d["joint_names"]), clip)
    assert use.max() < 1.0, clip


def test_every_trick_lands_level():
  up = torch.tensor([[0.0, 0.0, 1.0]])
  for name, t in TRICKS.items():
    q = trick_quat(torch.tensor([[t.spin, t.flip]]))
    assert torch.allclose(rotate(q, up), up, atol=1e-4), name
    nose = rotate(q, torch.tensor([[1.0, 0.0, 0.0]]))[0]
    assert abs(abs(nose[0].item()) - 1) < 1e-4, name


@pytest.mark.parametrize("lane", [2, 5, 6])
def test_lanes_only_get_tricks_that_fit(lane):
  env = make("Freestyle", n=512, lanes=(lane, lane), curriculum=False)
  env.reset()
  s = snow(env)
  allowed = {(CLIPS.index(t.clip), round(t.spin, 3), round(t.flip, 3))
             for t in TRICKS.values() if t.lane <= lane}
  seen = {(c // VARIANTS, round(a, 3), round(b, 3))
          for c, (a, b) in zip(s.clip.tolist(), s.trick.tolist(), strict=True)}
  assert seen == allowed
  env.close()


def test_grab_state_matches_the_clip():
  env = make("Grab", n=256, midair_prob=1.0, lanes=(5, 5), curriculum=False, joint_noise=0.0)
  env.reset()
  s = snow(env)
  holding = s.grab_wanted > 0.999
  assert holding.sum() > 10
  # Posed from the clip, the hand is on its grab point.
  assert s.grab_offset[holding].norm(dim=-1).max() < 0.02
  assert mdp.grab(env)[holding].min() > 0.95
  assert not s.grab_ok.any()
  env.step(torch.zeros(256, 29))
  assert (s.grab_time > 0).any()
  env.close()


def test_steady_rotation_is_tracked_for_corks():
  """Turning about the commanded axis reaches the commanded (spin, flip)."""
  env = make("Cork", n=64, midair_prob=1.0, lanes=(5, 5), curriculum=False)
  env.reset()
  s = snow(env)
  up = s.park.base_normal(s.board_pos[:, 0])
  side = torch.tensor([0.0, 1.0, 0.0])
  ang = 2 * math.pi * (s.trick[:, :1] * up + s.trick[:, 1:] * side)
  s.rotation[:], s.air_time[:], s.trick_done[:] = 0.0, 0.1, False
  for _ in range(100):
    s._track(torch.zeros(64), ang * 0.01 / env.physics_dt)
  assert torch.allclose(s.rotation, s.trick, atol=1e-3)
  env.close()


def test_grab_requires_a_continuous_hold_and_latches():
  env = make("Grab", n=2)
  try:
    env.reset()
    s = snow(env)
    assert s.has_grab.all()
    for step in range(6):
      s._track_grab(torch.tensor([step != 3, step != 5]), 0.02)
    assert s.grab_ok.tolist() == [False, True]
    s.trick_done[:] = True
    s.landed_align[:] = 1.0
    s.since_landing[:] = 0.51
    assert s.clean.tolist() == [False, True]
    s.invalid_contact[:] = True
    assert not s.clean.any()
    assert not mdp.rode_away(env).any()
    env.reset()
    assert not s.invalid_contact.any() and not s.grab_ok.any()
  finally:
    env.close()


def test_grab_clips_touch_the_solid_board_without_entering_it():
  model = make_spec().compile()
  model.pair_margin[:] = 0.05
  data, d = mujoco.MjData(model), np.load(CLIP_FILE)
  solid = {i for i in range(model.ngeom) if model.geom(i).name.endswith("_solid")}
  for clip, (_, grab) in CLIP_PARTS.items():
    if grab is None:
      continue
    hand = GRABS[grab].hand
    for q, w, point in zip(d[f"{clip}/joint_pos"], d[f"{clip}/grab_weight"], d[f"{clip}/grab_point"]):
      for x, held in zip(q[::2], w[::2]):
        data.qpos[7:] = x
        mujoco.mj_forward(model, data)
        gaps = [c.dist for c in data.contact if c.geom1 in solid and c.geom2 in solid]
        assert min(gaps, default=0) > -2e-3, clip
        if held > 0.999:
          board = data.body("board")
          reach = board.xmat.reshape(3, 3).T @ (data.geom(f"{hand}_hand_collision").xpos - board.xpos)
          assert np.linalg.norm(reach - point) < 0.02, clip
          assert min(gaps) < 0.02, clip
