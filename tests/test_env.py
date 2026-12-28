import math

import numpy as np
import pytest
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from g1_snowboard import mdp
from g1_snowboard.mdp import snow
from g1_snowboard.reference import ReferenceLibrary

TASKS = ["Ride", "Jump", "Spin", "Backflip", "Grab", "Cork", "Freestyle"]


def make(task, n=32, **reset):
  cfg = load_env_cfg(f"Snowboard-{task}-G1")
  cfg.scene.num_envs, cfg.seed = n, 0
  cfg.events["reset_rider"].params.update(reset)
  return ManagerBasedRlEnv(cfg, device="cpu")


@pytest.mark.parametrize("task", TASKS)
def test_random_actions_stay_finite(task):
  env = make(task)
  obs, _ = env.reset()
  dims = env.action_manager.total_action_dim
  assert dims == 29
  for _ in range(120):
    obs, rew, *_ = env.step(0.5 * torch.randn(32, dims))
    assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
    assert not env.termination_manager.get_term("nan").any()
  assert obs["actor"].shape[1] == make_dim(env)
  env.close()


def make_dim(env):
  return 5 * (6 + 29 * 3) + 2 + 5 * 29 + 2


def test_feet_stay_in_bindings_and_board_starts_on_snow():
  env = make("Ride", joint_noise=0.0, speed_range=(0.0, 0.0))
  env.reset()
  s = snow(env)
  p = s.board_pos
  assert (p[:, 2] - s.park.height(p[:, 0], p[:, 1])).abs().max() < 0.02
  names = env.scene["robot"].body_names
  ids = [names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
  gap = lambda: (lambda b: (b[:, 0] - b[:, 1]).norm(dim=-1))(  # noqa: E731
    env.scene["robot"].data.body_link_pos_w[:, ids])
  start = gap().clone()
  for _ in range(40):
    env.step(0.5 * torch.randn(32, 29))
    assert (gap() - start[0]).abs().max() < 0.02
  env.close()


@pytest.mark.parametrize("task", ["Spin", "Backflip", "Cork"])
def test_midair_starts_rotate_towards_the_trick(task):
  env = make(task, n=64, midair_prob=1.0, lanes=(5, 5), curriculum=False)
  env.reset()
  s = snow(env)
  assert (s.air_time > 0).all()
  before = s.remaining.abs().sum(-1).clone()
  # Rotation only counts after 0.06 s of flight.
  long_flight = (s.air_time > 0.06) & (s.air_time < 0.4)
  progress = torch.zeros(64)
  for _ in range(8):
    env.step(torch.zeros(64, 29))
    progress += s.progress
  assert long_flight.sum() > 8
  assert (progress[long_flight] > 0.05).all()
  assert torch.allclose(
    before[long_flight] - s.remaining.abs().sum(-1)[long_flight],
    progress[long_flight], atol=0.02)
  env.close()


def test_landing_is_scored_once():
  env = make("Jump", n=64, midair_prob=1.0, lanes=(3, 3), curriculum=False)
  env.reset()
  s, pulses = snow(env), torch.zeros(64)
  alive = torch.ones(64, dtype=torch.bool)
  for _ in range(60):
    _, _, term, timeout, _ = env.step(torch.zeros(64, 29))
    alive &= ~(term | timeout)
    pulses += s.just_landed & alive
  assert pulses.max() == 1
  assert pulses.sum() > 5
  env.close()


def test_bigger_kickers_give_more_air():
  air = []
  for lane in (0, 1, 3, 5, 6):
    env = make("Jump", n=16, midair_prob=0.0, lanes=(lane, lane), curriculum=False,
               x_range=(8.9, 9.0), speed_range=(8.0, 8.1), switch_prob=0.0)
    env.reset()
    s, best = snow(env), torch.zeros(16)
    alive = torch.ones(16, dtype=torch.bool)
    for _ in range(75):
      _, _, term, timeout, _ = env.step(torch.zeros(16, 29))
      alive &= ~(term | timeout)
      best = torch.where(alive, torch.maximum(best, s.air_time), best)
    air.append(best.median().item())
    env.close()
  print(air)
  assert air[0] < 0.15 and air[1] < air[2] < air[3]
  assert air[3] > 0.45
  # An uncontrolled rider tips over before landing the big air jump (see test_park.py).
  assert air[4] > 0.6


def test_midair_starts_match_the_reference():
  env = make("Spin", n=64, midair_prob=1.0, lanes=(5, 5), curriculum=False, joint_noise=0.0)
  env.reset()
  s = snow(env)
  assert ((s.phase >= 1) & (s.phase < 2.05)).all()
  flying = s.air_time > 0.06
  assert mdp.reference_pose(env)[flying].min() > 0.85
  assert mdp.reference_rotation(env)[flying].min() > 0.5
  # A pose away from the clip scores lower.
  good = mdp.reference_pose(env).clone()
  robot = env.scene["robot"]
  q = robot.data.joint_pos + 0.4
  robot.write_joint_state_to_sim(q, torch.zeros_like(q))
  assert (mdp.reference_pose(env) < 0.5 * good).all()
  env.close()


def test_phase_advances_through_a_jump():
  env = make("Jump", n=8, midair_prob=0.0, lanes=(5, 5), curriculum=False,
             x_range=(9.0, 9.1), speed_range=(8.0, 8.1), switch_prob=0.0)
  env.reset()
  s, seen = snow(env), []
  alive = torch.ones(8, dtype=torch.bool)
  for _ in range(70):
    _, _, term, timeout, _ = env.step(torch.zeros(8, 29))
    alive &= ~(term | timeout)
    seen.append(torch.where(alive, s.phase, torch.nan))
  seen = torch.stack(seen)
  assert (seen[0] < 0.3).all()
  top = torch.nan_to_num(seen, nan=0.0).max(0).values
  assert top.median() > 1.7
  step = seen[1:] - seen[:-1]
  assert step[~step.isnan()].min() > -0.1
  env.close()


def test_loads_a_custom_clip(tmp_path):
  env = make("Jump", n=2)
  names = env.scene["robot"].joint_names
  q = np.linspace(0, 1, 100)[:, None].repeat(len(names), 1)
  np.savez(tmp_path / "clip.npz", joint_pos=q, joint_names=np.array(names),
           start=0, takeoff=30, landing=60, end=99)
  lib = ReferenceLibrary(names, "cpu", {"straight": str(tmp_path / "clip.npz")})
  got = lib.sample(lib.joint_pos, torch.tensor([0, 0]), torch.tensor([1.0, 2.0]))
  assert torch.allclose(got[:, 0], torch.tensor([30 / 99, 60 / 99]), atol=0.01)
  env.close()


def test_contact_is_fresh_and_binding_holds_under_impact():
  env = make("Ride", n=2, joint_noise=0.0, speed_range=(0., 0.))
  try:
    env.reset()
    s = snow(env)
    robot = env.scene["robot"]
    velocity = torch.zeros(2, 6)
    velocity[:, 2] = -5.
    robot.write_root_link_velocity_to_sim(velocity)
    samples = []
    track = s._track

    def record(force, omega):
      samples.append((s.board_pos.clone(), s.binding_gap.clone(), force.clone()))
      track(force, omega)

    s._track = record
    for _ in range(5):
      env.step(torch.zeros(2, 29))
    assert len(samples) == 5 * env.cfg.decimation
    assert not torch.equal(samples[0][0], samples[1][0])
    assert torch.stack([x[2] for x in samples]).max() > 1000
    assert torch.stack([x[1] for x in samples]).max() < s.cfg.max_binding_gap
  finally:
    env.close()


def test_deep_and_inverted_contact_disqualify_landing():
  env = make("Ride", n=3, joint_noise=0.0)
  try:
    env.reset()
    s = snow(env)
    robot = env.scene["robot"]
    pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], -1)
    pose[0, 2] -= 0.15
    # Roll the whole rider around the board axis so the bindings stay closed.
    from mjlab.utils.lab_api.math import quat_mul
    from g1_snowboard.snow import rotate
    q = torch.cat([torch.zeros(1), s.board_axis(0)[1]])
    pose[1, :3] = s.board_pos[1] + rotate(q, pose[1, :3] - s.board_pos[1])
    pose[1, 3:] = quat_mul(q[None], pose[1:2, 3:])[0]
    robot.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    s._check_contact(torch.full((3,), 350.))
    assert s.invalid_contact.tolist() == [True, True, False]
    s.trick_done[:] = True
    s.landed_align[:] = 1.0
    s.since_landing[:] = 0.6
    assert s.clean.tolist() == [False, False, True]
  finally:
    env.close()


def test_big_air_lane_boundary_reserves_space_for_a_sideways_board():
  from types import SimpleNamespace
  from g1_snowboard.park import Park, ParkCfg
  from g1_snowboard.snow import BoardCfg, SnowCfg, SnowModel

  park = Park(ParkCfg())
  model = SnowModel(BoardCfg(), SnowCfg(), park)
  lane = torch.full((3,), 6)
  pos = torch.zeros(3, 3)
  pos[:, 0] = 41.47
  pos[:, 1] = park.lane_y(lane) - torch.tensor([2.5, 2.7, 3.05])
  rider = SimpleNamespace(board_pos=pos, park=park, model=model, lane=lane,
                          cfg=SimpleNamespace(park=park.cfg))
  env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: rider))
  assert mdp.left_lane(env).tolist() == [False, True, True]
  assert model.radius >= model.outline.norm(dim=-1).max().item() - 1e-6
  assert park.lane_of(pos[:, 1] - model.radius).tolist() == [6, 6, 5]


@pytest.mark.parametrize("dt", [0.002, 0.02])
def test_touchdown_freezes_flight_and_alignment(monkeypatch, dt):
  """Neither the simulator nor imagination should credit a spin on snow."""
  from types import SimpleNamespace

  env = make("Jump", n=4, midair_prob=0.0, joint_noise=0.0)
  try:
    env.reset()
    s = snow(env)
    monkeypatch.setattr(s, "_env", SimpleNamespace(physics_dt=dt, device=env.device,
                                                   num_envs=env.num_envs))
    s.air_time[:] = torch.tensor([0.4, 0.4, 0.24, 0.4])
    s.trick[:] = torch.tensor([1., 0.])
    s.rotation[:] = torch.tensor([0.9, 0.])
    up = s.park.base_normal(s.board_pos[:, 0], s.lane)
    along = s.board_axis(0) * 8
    velocity = along.clone()
    velocity[0] = torch.cross(up[0], along[0], dim=-1)
    velocity[1] *= -1
    velocity[3] = 0
    monkeypatch.setattr(mdp.SnowAction, "board_vel", property(lambda self: velocity))
    load = torch.full((4,), 360.)
    spin = 4 * torch.pi * up
    s._track(load, spin)
    velocity[:] = along
    for _ in range(round(0.06 / dt)):
      s._track(load, spin)
    assert s.trick_done.tolist() == [True, True, False, True]
    torch.testing.assert_close(s.landed_air_time, torch.tensor([0.4, 0.4, 0., 0.4]))
    torch.testing.assert_close(s.landed_error, torch.tensor([0.1, 0.1, 0., 0.1]))
    assert not s.progress.any()
    assert s.valid_landing.tolist() == [False, True, False, False]
    assert mdp.rode_away(env)[1]
    s._track(torch.zeros_like(load), spin)
    assert not mdp.rode_away(env).any()
    s._track(load, spin)
    assert not s.aligned_landing[0]
  finally:
    env.close()


def test_distributed_drag_matches_translation_and_opposes_rotation():
  from types import SimpleNamespace

  env = make("Ride", n=2)
  try:
    s = snow(env)
    air = s.air_drag
    assert len(set(s.wrench_ids.tolist())) == len(s.wrench_ids)
    assert len(air.ids) > 5
    assert s.board_id[0] not in air.ids
    n = len(env.scene["robot"].body_names)
    # Pure translation, then a rigid yaw about the origin.
    body = torch.zeros(2, n, 3)
    body[1, :, 1] = torch.linspace(-0.5, 0.5, n)
    omega = torch.zeros_like(body)
    omega[1, :, 2] = 3.
    v = torch.cross(omega, body, dim=-1)
    v[0, :, 0] = 10.
    data = SimpleNamespace(body_com_vel_w=torch.cat([v, omega], -1),
                           body_link_quat_w=torch.tensor([1., 0., 0., 0.]).expand(2, n, -1))
    force, moment = air(data, torch.full((2, 1), s.cfg.snow.drag))
    torch.testing.assert_close(force[0].sum(0), torch.tensor([-100 * s.cfg.snow.drag, 0., 0.]))
    torque = moment + torch.cross(body[:, air.ids], force, dim=-1)
    assert torque[1, :, 2].sum() < 0
    power = force * v[:, air.ids] + moment * omega[:, air.ids]
    assert (power.sum(-1) <= 1e-6).all()
  finally:
    env.close()


@pytest.mark.parametrize("pull", [50.0, 400.0])
@pytest.mark.parametrize("pose", ["flat on deck", "fingers first", "over the edge"])
def test_hand_cannot_pass_through_or_lock_onto_the_board(pose, pull):
  """A free 1.5 kg hand pulled at the solid board stays out and comes away again."""
  import mujoco
  from g1_snowboard.robot import HAND_RADIUS, make_spec

  model = make_spec().compile()
  half = model.geom("board_centre_solid").size
  spec = mujoco.MjSpec()
  spec.option.timestep, spec.option.gravity = 0.002, [0, 0, 0]
  spec.worldbody.add_geom(name="deck", type=mujoco.mjtGeom.mjGEOM_BOX, size=half)
  hand = spec.worldbody.add_body(name="hand")
  hand.add_freejoint()
  # The four spheres of make_spec, along the hand.
  for i, x in enumerate((-0.096, -0.041, 0.0, 0.041)):
    hand.add_geom(name=f"s{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[HAND_RADIUS, 0, 0],
                  pos=[x, 0, 0], mass=0.375, contype=0, conaffinity=0)
    spec.add_pair(geomname1=f"s{i}", geomname2="deck", condim=3, solref=[0.006, 1.0])
  m = spec.compile()
  d = mujoco.MjData(m)
  down = [math.sqrt(0.5), 0, math.sqrt(0.5), 0]  # Fingers point at the deck.
  start, quat, toward = {
    "flat on deck": ([0, 0, 0.1], [1, 0, 0, 0], [0, 0, -1]),
    "fingers first": ([0, 0, 0.14], down, [0, 0, -1]),
    "over the edge": ([0, half[1] + 0.06, 0], down, [0, -1, 0]),
  }[pose]
  d.qpos[:3], d.qpos[3:] = start, quat
  side = np.sign(np.dot(start, np.negative(toward)))
  depth = 0.0
  for step in range(400):
    d.xfrc_applied[1, :3] = np.multiply(toward, pull if step < 250 else -20.0)
    mujoco.mj_step(m, d)
    depth = max(depth, -min((c.dist for c in d.contact), default=0.0))
  # Well short of a sphere's centre reaching the deck, where contact would flip.
  assert depth < 0.012
  if pose == "over the edge":
    return  # A free hand may roll over the edge and slide off. It never enters.
  away = np.dot(d.qpos[:3], np.negative(toward)) * side
  assert d.ncon == 0 and away > np.dot(start, np.negative(toward)) * side


def test_boots_do_not_touch_the_solid_board():
  env = make("Ride", n=2, joint_noise=0.0)
  try:
    model = env.sim.mj_model
    names = [model.geom(i).name for i in range(model.ngeom)]
    solids = {i for i, n in enumerate(names) if n.endswith("_solid")}
    assert len(solids) == 11 and model.npair == 24
    touching = {tuple(p) for p in zip(model.pair_geom1.tolist(), model.pair_geom2.tolist())}
    arm = ("wrist", "palm", "knuckles", "fingers")
    assert all(any(k in names[a] + names[b] for k in arm) for a, b in touching)
    assert all(model.geom_contype[i] == model.geom_conaffinity[i] == 0 for i in solids)
  finally:
    env.close()


def test_pose_refresh_matches_a_full_forward_pass():
  # The cheap refresh must leave the trajectory bit-identical.
  results = []
  for full in (False, True):
    torch.manual_seed(0)
    env = make("Freestyle", n=8)
    try:
      if full:
        snow(env).refresh = env.sim.forward
      env.reset()
      noise = torch.Generator().manual_seed(1)
      for _ in range(40):
        env.step(0.3 * torch.randn(8, 29, generator=noise))
      d = env.sim.data
      results.append((d.qpos.clone(), d.qvel.clone(), snow(env).normal_force.clone()))
    finally:
      env.close()
  for a, b in zip(*results):
    assert torch.equal(a, b)


def test_motor_torque_follows_the_speed_curve():
  from g1_snowboard.motors import N7520_22, torque_speed_clip

  curve = N7520_22
  knee, no_load = curve["knee"], curve["no_load"]
  vel = torch.tensor([0., knee, (knee + no_load) / 2, no_load, 30., knee, -knee])
  ask = torch.tensor([500., 500., 500., 500., 500., -500., 500.])
  out = torque_speed_clip(ask, vel, *(torch.tensor(v) for v in curve.values()))
  drive, brake = curve["drive"], curve["brake"]
  torch.testing.assert_close(out, torch.tensor([brake, drive, drive / 2, 0., 0., -brake, brake]))
  small = torch.tensor([3., -3.])
  torch.testing.assert_close(
    torque_speed_clip(small, torch.zeros(2), *(torch.tensor(v) for v in curve.values())), small)


def test_every_joint_uses_a_measured_motor():
  from g1_snowboard.motors import G1Motor

  env = make("Freestyle", n=2)
  try:
    robot = env.scene["robot"]
    motors = [a for a in robot.actuators if isinstance(a, G1Motor)]
    assert sum(len(a.target_names) for a in motors) == 29 == len(robot.joint_names)
    env.reset()
    s = snow(env)
    env.step(torch.ones(2, 29))
    s.air_time[:] = torch.tensor([0.5, 0.0])
    s.trick_done[:] = False
    env.action_manager.prev_action[:] = 0
    rate = mdp.air_action_rate(env)
    assert rate[0] == pytest.approx(29) and rate[1] == 0
  finally:
    env.close()
