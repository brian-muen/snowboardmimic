"""Physics checks on the snow model, using a free rigid board with a rider's mass."""

import math

import mujoco
import numpy as np
import pytest
import torch

from g1_snowboard.park import Park, ParkCfg
from g1_snowboard.snow import BoardCfg, SnowCfg, SnowModel

FLAT = ParkCfg(slope_deg=0.0, kicker_heights=(0.0,), kicker_lengths=(3.0,))
SLOPE = ParkCfg(kicker_heights=(0.0,), kicker_lengths=(3.0,))
MASS = 36.8
DT = 0.002


def simulate(park, vel, yaw=0.0, roll=0.0, seconds=1.0, hold_tilt=True, descent=0.0,
             spin=0., dt=DT):
  """Slide a board. With hold_tilt, roll and pitch are fixed, as if by the rider."""
  spec = mujoco.MjSpec()
  spec.option.timestep = dt
  b = spec.worldbody.add_body(name="b", mass=MASS, inertia=[1.0, 2.0, 1.5], explicitinertial=True)
  # Unset, MuJoCo copies the body quaternion into the inertial frame.
  b.ipos, b.iquat = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
  model = SnowModel(BoardCfg(), SnowCfg(), Park(park))
  theta = math.radians(park.slope_deg)
  qs, qy, qr, q = (np.zeros(4) for _ in range(4))
  mujoco.mju_axisAngle2Quat(qs, np.array([0.0, 1, 0]), theta)
  mujoco.mju_axisAngle2Quat(qy, np.array([0.0, 0, 1]), yaw)
  mujoco.mju_axisAngle2Quat(qr, np.array([1.0, 0, 0]), roll)
  mujoco.mju_mulQuat(q, qs, qy)
  mujoco.mju_mulQuat(q, q.copy(), qr)
  mat = np.empty(9)
  mujoco.mju_quat2Mat(mat, q)
  mat = mat.reshape(3, 3)
  normal = np.array([math.sin(theta), 0, math.cos(theta)])
  if hold_tilt:
    # Allow world translation and rotation about the slope normal only.
    b.quat = q
    for axis in mat:
      b.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
    b.add_joint(type=mujoco.mjtJoint.mjJNT_HINGE, axis=mat.T @ normal)
  else:
    b.add_freejoint()
  m = spec.compile()
  d = mujoco.MjData(m)
  if not hold_tilt:
    d.qpos[3:] = q
  low = (model.points.numpy() @ mat.T @ normal).min()
  clearance = 0.001 if descent else -0.003
  d.qpos[2] = (clearance - low) / normal[2]
  d.qvel[:3] = [vel[0] * math.cos(theta), vel[1], -vel[0] * math.sin(theta)]
  d.qvel[:3] -= descent * normal
  if hold_tilt:
    d.qvel[3] = spin
  tensor = lambda a: torch.tensor(np.array(a), dtype=torch.float)[None]
  log = []
  for _ in range(round(seconds / dt)):
    mujoco.mj_forward(m, d)
    ang = normal * d.qvel[3] if hold_tilt else d.xmat[1].reshape(3, 3) @ d.qvel[3:]
    f, t, n = model(tensor(d.xpos[1]), tensor(d.xquat[1]), tensor(d.xipos[1]),
                    tensor(d.qvel[:3]), tensor(ang))
    d.xfrc_applied[1, :3], d.xfrc_applied[1, 3:] = f[0].numpy(), t[0].numpy()
    mujoco.mj_step(m, d)
    log.append(np.concatenate([d.qpos[:3], d.qvel[:3], [n.item(), d.qpos[3], d.qvel[3]],
                               f[0].numpy(), [normal @ t[0].numpy()]]))
  return np.array(log)


def test_rests_with_correct_load():
  log = simulate(FLAT, (0, 0), hold_tilt=False, seconds=3)
  assert log[-50:, 6].mean() == pytest.approx(MASS * 9.81, rel=0.02)
  assert np.abs(log[-1, 3:6]).max() < 0.01


def test_glides_down_the_fall_line():
  log = simulate(SLOPE, (1, 0), seconds=1)
  th = math.radians(SLOPE.slope_deg)
  a = (np.hypot(log[-1, 3], log[-1, 5]) - np.hypot(log[249, 3], log[249, 5])) / 0.5
  assert a == pytest.approx(9.81 * (math.sin(th) - 0.04 * math.cos(th)), rel=0.05)


def test_sideslip_needs_a_lifted_leading_edge():
  # Negative roll lifts the downhill edge at this heading.
  held = simulate(SLOPE, (0, 0), yaw=math.pi / 2, roll=math.radians(-25), seconds=1.5)
  slip = simulate(SLOPE, (0, 0), yaw=math.pi / 2, roll=math.radians(-4), seconds=1.5)
  flat = simulate(SLOPE, (0, 0), yaw=math.pi / 2, roll=0.0, seconds=1.5)
  assert abs(held[-1, 3]) < 0.3
  assert slip[-1, 3] > 1.5
  # Flat, the downhill edge is buried and has to shear snow.
  assert flat[-1, 3] < 0.5


@pytest.mark.parametrize("roll_deg", [25, -25])
def test_tilted_board_carves_towards_its_engaged_edge(roll_deg):
  log = simulate(FLAT, (5, 0), roll=math.radians(roll_deg), seconds=1.0)
  heading = math.atan2(log[-1, 4], log[-1, 3])
  # Positive roll lifts the heel edge (+y) and digs in the toe edge (-y).
  assert heading * roll_deg < 0
  assert 0.3 < abs(heading) < 1.6
  assert np.hypot(log[-1, 3], log[-1, 4]) > 3.5  # A carve keeps most of its speed.


def test_flat_board_goes_straight():
  log = simulate(FLAT, (5, 0), seconds=1.0)
  assert abs(log[-1, 4]) < 0.05


def test_surface_gradient_matches_finite_differences():
  park = Park(ParkCfg())
  x = torch.rand(4000, dtype=torch.float64) * 70
  y = (torch.rand(4000, dtype=torch.float64) - 0.5) * 40
  e = 1e-5
  _, hx, hy = park.height_grad(x, y)
  fx = (park.height(x + e, y) - park.height(x - e, y)) / (2 * e)
  fy = (park.height(x, y + e) - park.height(x, y - e)) / (2 * e)
  # Ignore the few samples that straddle a crease.
  assert ((fx - hx).abs() < 1e-3).double().mean() > 0.995
  assert ((fy - hy).abs() < 1e-3).double().mean() > 0.995


def test_grip_and_glide_change_independently():
  model = SnowModel(BoardCfg(), SnowCfg(), Park(FLAT))
  pos = torch.tensor([[0., 0., -0.01]]).repeat(3, 1)
  quat = torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1)
  vel = torch.tensor([[10., 10., 0.]]).repeat(3, 1)
  args = pos, quat, pos, vel, torch.zeros_like(vel)
  dynamics = torch.tensor([[0., 0., 0.], [0.15, 0., 0.], [0., 0.15, 0.]])
  force, _, load = model(*args, dynamics)
  nominal = model(*args)[0][0]
  torch.testing.assert_close(force[0], nominal)
  assert force[1, 0] < nominal[0] and force[2, 1] < nominal[1]
  torch.testing.assert_close(load, load[0].expand_as(load))


def test_contact_samples_match_rendered_base():
  board = BoardCfg()
  model = SnowModel(board, SnowCfg(), Park(FLAT))
  x, w, z = board.profile()
  for px, py, pz in model.points.tolist():
    i = np.argmin(abs(x - px))
    assert px == pytest.approx(x[i], abs=1e-6)
    assert pz == pytest.approx(z[i], abs=1e-6)
    if py:
      assert abs(py) == pytest.approx(w[i], abs=1e-6)
  assert model.area.sum().item() == pytest.approx(np.sum(np.diff(x) * (w[1:] + w[:-1])))


def impact(dt):
  """Same normal impact on a flat and a 25-degree edged board, fixed attitude."""
  model = SnowModel(BoardCfg(), SnowCfg(), Park(FLAT))
  angle = math.radians(25)
  quat = torch.tensor([[1., 0., 0., 0.], [math.cos(angle/2), math.sin(angle/2), 0., 0.]])
  pos = torch.zeros(2, 3)
  pos[:, 2] = torch.tensor([0., model.points[:, 1].abs().max() * math.sin(angle)])
  vel = torch.zeros_like(pos)
  vel[:, 2] = -5.
  peak = torch.zeros(2)
  impulse = torch.zeros(2)
  from g1_snowboard.snow import rotate
  low = rotate(quat[:, None], model.points.expand(2, -1, -1))[:, :, 2].amin(1)
  for _ in range(round(0.12 / dt)):
    _, _, load = model(pos, quat, pos, vel, torch.zeros_like(pos))
    peak = torch.maximum(peak, -pos[:, 2] - low)
    impulse += dt * load
    vel[:, 2] += dt * (load / MASS - 9.81)
    pos += dt * vel
  return peak, impulse


def test_impact_convergence():
  peak, impulse = impact(0.002)
  finer, reference = impact(0.001)
  assert (peak > 0).all() and (peak < 0.10).all()
  torch.testing.assert_close(peak, finer, atol=0.003, rtol=0)
  torch.testing.assert_close(impulse, reference, atol=0, rtol=0.05)


def test_shallow_edge_touchdown_does_not_force_a_carve():
  # Start 1 mm above flat snow. At the engagement threshold only the
  # off-centre glide drag should yaw the board, even during peak impact.
  row = simulate(FLAT, (8, 0), roll=math.radians(2), seconds=0.5, descent=3)[-1]
  assert abs(row[7]) < math.radians(5)
  assert abs(math.atan2(row[4], row[3])) < math.radians(2)


def test_skidding_contact_dissipates_energy_with_residual_spin():
  model = SnowModel(BoardCfg(), SnowCfg(), Park(FLAT))
  roll = torch.deg2rad(torch.tensor([-20., -10., -2., 0., 2., 10., 20.])).repeat(2)
  zeros = torch.zeros_like(roll)
  q = torch.stack([(roll/2).cos(), (roll/2).sin(), zeros, zeros], -1)
  pos = torch.stack([zeros, zeros, 0.115 * roll.sin().abs() - 0.004], -1)
  vel = torch.tensor([8., 3., 0.]).expand_as(pos)
  ang = torch.zeros_like(pos)
  ang[:7, 2], ang[7:, 2] = -2., 2.
  force, torque, load = model(pos, q, pos, vel, ang)
  assert (load > 0).all()
  assert ((vel * force + ang * torque).sum(-1) < 0).all()


def test_advancing_sidewall_sweeps_snow_once():
  # Flat, fully buried running surface with neither glide nor edge friction.
  board = BoardCfg()
  cfg = SnowCfg(snow_density=400., shear_strength=0., mu_flat=0., mu_edge=0., mu_glide=0.)
  model = SnowModel(board, cfg, Park(FLAT))
  pos = torch.zeros(5, 3)
  pos[:, 2] = torch.tensor([-0.004, -0.004, -0.004, -0.004, 0.002])
  quat = torch.tensor([[1., 0., 0., 0.]]).expand(5, -1)
  vel = torch.tensor([[0., 4., 0.], [0., -4., 0.], [0., 8., 0.],
                      [8., 0., 0.], [0., 4., 0.]])
  force, torque, _ = model(pos, quat, pos, vel, torch.zeros_like(pos))
  # The two raised tips are out of the snow. The rest span 1.05 m.
  expected = cfg.snow_density * 1.05 * 0.004 * 4**2
  torch.testing.assert_close(force[:, 1], expected * torch.tensor([-1., 1., -4., 0., 0.]))
  torch.testing.assert_close(torque[:, 2], torch.zeros(5), atol=1e-5, rtol=0)


@pytest.mark.parametrize("density", [0., 400.])
def test_saturated_skid_resists_spin(density):
  model = SnowModel(BoardCfg(), SnowCfg(snow_density=density), Park(FLAT))
  pos = torch.tensor([[0., 0., -0.004]]).expand(3, -1)
  quat = torch.tensor([[1., 0., 0., 0.]]).expand(3, -1)
  vel = torch.tensor([[8., 6., 0.]]).expand(3, -1)
  ang = torch.zeros(3, 3)
  ang[:, 2] = torch.tensor([-2., 0., 2.])
  _, torque, _ = model(pos, quat, pos, vel, ang)
  assert torque[0, 2] > 0 and torque[2, 2] < 0
  torch.testing.assert_close(torque[:, 2], -torque.flip(0)[:, 2], atol=1e-5, rtol=0)


def test_translation_and_spin_share_lateral_grip():
  cfg = SnowCfg(mu_glide=0., shear_strength=0.)
  model = SnowModel(BoardCfg(), cfg, Park(FLAT))
  pos = torch.tensor([[0., 0., -0.004]]).expand(3, -1)
  quat = torch.tensor([[1., 0., 0., 0.]]).expand(3, -1)
  vel = torch.tensor([[0., 6., 0.]]).expand(3, -1)
  ang = torch.zeros(3, 3)
  ang[:, 2] = torch.tensor([0., 2., 5.])
  force, torque, load = model(pos, quat, pos, vel, ang)
  # All stations except the raised tips are uniformly pressurized.
  weights = model.area * (model.points[:, 2] < 0.004)
  radius_sq = (weights * model.points[:, 0].square()).sum() / weights.sum()
  budget = force[:, 1].square() + torque[:, 2].square() / radius_sq
  torch.testing.assert_close(budget.sqrt(), cfg.mu_flat * load)
  assert force[0, 1] < force[1, 1] < force[2, 1] < 0
  assert torque[2, 2] < torque[1, 2] < 0


@pytest.mark.parametrize("roll_deg", [5, 10, 20, 30, 40])
def test_cross_slope_cutting_limit(roll_deg):
  # Straight edge isolates the cutting force from sidecut steering.
  cfg = SnowCfg(shear_strength=0.)
  model = SnowModel(BoardCfg(sidecut_radius=math.inf), cfg, Park(FLAT))
  roll = math.radians(roll_deg)
  pos = torch.tensor([[0., 0., 0.115 * math.sin(roll) - 0.004]])
  q = torch.tensor([[math.cos(roll / 2), math.sin(roll / 2), 0., 0.]])
  v = torch.tensor([[0., 6., 0.]])
  f, _, load = model(pos, q, pos, v, torch.zeros_like(v))
  assert load.item() > 0
  assert (-f[0, 1] / load[0]).item() == pytest.approx(cfg.mu_flat + math.tan(roll), abs=1e-5)


@pytest.mark.parametrize("tilt,spin,side", [(0., 6., 4.), (12., -4., 3.), (-25., 3., -5.)])
def test_oblique_touchdown_balance_and_convergence(tilt, spin, side):
  """No actor. Start clear of the surface with lateral slip and residual spin."""
  roll = math.radians(tilt)
  inertia = 2. * math.sin(roll)**2 + 1.5 * math.cos(roll)**2
  initial = np.array([9., side, -3.])
  results = []
  for dt in (0.002, 0.001):
    log = simulate(FLAT, initial[:2], roll=roll, spin=spin, descent=3., seconds=0.5, dt=dt)
    vel, rate = log[:, 3:6], log[:, 8]
    force, torque = log[:, 9:12], log[:, 12]
    impulse = dt * force.sum(axis=0)
    impulse[2] -= MASS * 9.81 * dt * len(log)
    np.testing.assert_allclose(MASS * (vel[-1] - initial), impulse, atol=1e-5)
    assert inertia * (rate[-1] - spin) == pytest.approx(dt * torque.sum(), abs=1e-5)
    # On flat terrain the normal force cannot do planar work. Check the
    # combined translation and rotation, including when yaw accelerates.
    prev = np.vstack([initial, vel[:-1]])
    omega = np.r_[spin, rate[:-1]]
    power = (force[:, :2] * prev[:, :2]).sum(axis=1) + torque * omega
    assert power.max() < 1e-4
    energy = MASS * (vel[:, :2]**2).sum(axis=1) + inertia * rate**2
    assert energy[-1] < MASS * initial[:2] @ initial[:2] + inertia * spin**2
    results.append((log[-1, 7], vel[-1], rate[-1]))
  coarse, fine = results
  assert abs(coarse[0] - fine[0]) < math.radians(2)
  # This rigid fixture has no legs, so it bounces. Compare planar motion.
  np.testing.assert_allclose(coarse[1][:2], fine[1][:2], atol=0.1)
  assert abs(coarse[2] - fine[2]) < 0.15


@pytest.mark.parametrize("descent", [1.0, 3.0, 5.0])
def test_light_board_under_a_sprung_rider_stays_down(descent):
  # The rigid 36.8 kg fixture bounces because it has no legs. Put the rider
  # on a spring and damper, as on the G1, and the 3.5 kg board must not leave.
  board = BoardCfg()
  model = SnowModel(board, SnowCfg(), Park(FLAT))
  rider, stiffness, damping = MASS - board.mass, 8000.0, 600.0
  z, y, vz, vy = 0.001, 0.0, -descent, -descent
  quat, still = torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.zeros(1, 3)
  load = []
  for _ in range(500):
    pos = torch.tensor([[0.0, 0.0, z]])
    f, _, _ = model(pos, quat, pos, torch.tensor([[8.0, 0.0, vz]]), still)
    leg = max(0.0, -stiffness * (y - z) - damping * (vy - vz))
    vz += DT * ((f[0, 2].item() - leg) / board.mass - 9.81)
    vy += DT * (leg / rider - 9.81)
    z, y = z + DT * vz, y + DT * vy
    load.append(f[0, 2].item())
  hit = next(i for i, f in enumerate(load) if f > 0)
  assert min(load[hit:hit + 250]) > 1.0
  assert np.mean(load[-50:]) == pytest.approx(MASS * 9.81, rel=0.02)


def test_buried_leading_edge_shears_snow_and_a_lifted_one_slides():
  cfg = SnowCfg(mu_flat=0., mu_edge=0., mu_glide=0.)
  model = SnowModel(BoardCfg(), cfg, Park(FLAT))
  pos = torch.tensor([[0., 0., -0.004]]).expand(2, -1)
  quat = torch.tensor([[1., 0., 0., 0.]]).expand(2, -1)
  vel = torch.tensor([[0., 4., 0.], [8., 0., 0.]])
  force, _, _ = model(pos, quat, pos, vel, torch.zeros(2, 3))
  # Measured law: failure force = strength x engaged length x depth.
  torch.testing.assert_close(force[0, 1].item(), -cfg.shear_strength * 1.05 * 0.004, rtol=1e-3, atol=0)
  assert force[1, 1].abs() < 1e-4

  # Sideways at 8 m/s, only the direction of tilt differs.
  slide, catch = (simulate(FLAT, (8., 0.), yaw=math.pi / 2, roll=math.radians(r), seconds=0.4)
                  for r in (20, -20))
  lost = sorted(8. - log[-1, 3] for log in (slide, catch))
  assert lost[1] > 1.5 * lost[0]
