"""Rider state, resets, observations, rewards and terminations."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_mul

from .park import Park, ParkCfg
from .reference import CLIPS, VARIANTS, ReferenceLibrary
from .robot import _foot_in_board
from .snow import BoardCfg, SnowCfg, SnowModel, rotate
from .tricks import TRICKS

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

G = 9.81


@dataclass(kw_only=True)
class SnowActionCfg(ActionTermCfg):
  """Zero-dimensional action term that applies snow forces on every physics substep."""

  park: ParkCfg = field(default_factory=ParkCfg)
  snow: SnowCfg = field(default_factory=SnowCfg)
  board: BoardCfg = field(default_factory=BoardCfg)
  cuda_graph: bool = False
  randomize_physics: bool = True
  # Independent fractional half-widths for glide friction, lateral grip and drag.
  dynamics_ranges: tuple[float, float, float] = (0.15, 0.15, 0.10)
  speed_range: tuple[float, float] = (3.0, 8.0)
  lane_offset_range: tuple[float, float] = (-1.0, 1.0)
  offset_resample_s: float | None = None
  """Resample the lateral target this often. None keeps it fixed for the episode."""
  reference_files: dict[str, str] = field(default_factory=dict)
  """Your own clips by name (see reference.CLIPS), replacing the bundled ones."""
  # Open-loop commands for a surveyed start. No measured flight state is used.
  play_reference: bool = False
  takeoff_s: float = 2.35
  flight_s: float = 1.5
  windup_s: float = 0.65
  approach_length: float = 5.0
  """Distance before the lip over which the approach phase runs (m)."""
  recovery_time: float = 0.8
  """Duration of the landing phase (s)."""
  min_jump_time: float = 0.25
  """Shorter flights do not count as a jump."""
  min_landing_align: float = math.sqrt(0.5)
  """At touchdown, along-board speed must at least match sideways speed."""
  max_depth: float = 0.10
  max_binding_gap: float = 0.02
  min_base_cos: float = 0.5  # At most 60 degrees from the local snow normal.
  grab_radius: float = 0.08
  """The hand counts as holding the board within this distance of the grab point (m)."""
  min_grab_time: float = 0.1
  """A grab trick needs this much holding time to count as done (s)."""

  def build(self, env: ManagerBasedRlEnv) -> SnowAction:
    return SnowAction(self, env)


class RiderDrag:
  """Distribute the rider's CdA among the G1's exposed links."""

  def __init__(self, model, robot, device):
    # Sphere and capsule mean projected areas (one quarter surface area).
    # Combine proxies on the same link at their area centroid.
    ids = robot.indexing.body_ids.tolist()
    area = np.zeros(len(ids))
    moment = np.zeros((len(ids), 3))
    for g in robot.indexing.geom_ids.tolist():
      if not model.geom(g).name.endswith("_collision"):
        continue
      r, half, _ = model.geom_size[g]
      kind = model.geom_type[g]
      if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        half = 0.0
      elif kind != mujoco.mjtGeom.mjGEOM_CAPSULE:
        raise ValueError(f"Expected a G1 sphere or capsule: {model.geom(g).name}")
      i = ids.index(model.geom_bodyid[g])
      weight = math.pi * r * (r + half)
      area[i] += weight
      moment[i] += weight * model.geom_pos[g]
    active = np.flatnonzero(area)
    if not len(active):
      raise ValueError("Missing G1 collision geometry for drag")
    self.ids = torch.as_tensor(active, device=device)
    offsets = moment[active] / area[active, None] - model.body_ipos[np.array(ids)[active]]
    self.offsets = torch.tensor(offsets, dtype=torch.float32, device=device)
    self.weights = torch.tensor(area[active, None] / area.sum(), dtype=torch.float32, device=device)

  def __call__(self, data, coefficient):
    vel = data.body_com_vel_w[:, self.ids]
    arm = rotate(data.body_link_quat_w[:, self.ids], self.offsets.expand_as(vel[..., :3]))
    v = vel[..., :3] + torch.cross(vel[..., 3:], arm, dim=-1)
    drag = -coefficient[:, None] * self.weights * v.norm(dim=-1, keepdim=True).clamp(max=40.0) * v
    return drag, torch.cross(arm, drag, dim=-1)


class PoseRefresh:
  """Update link poses and velocities after integration.

  mj_step integrates qpos/qvel after deriving the link transforms. The snow
  only needs the new kinematics. sim.forward() would also run collision and
  the constraint solve, which the next mj_step repeats from the same state.
  """

  def __init__(self, sim):
    self.sim, self.graph, self.source = sim, None, None

  def _run(self):
    m, d = self.sim.wp_model, self.sim.wp_data
    mjwarp.kinematics(m, d)
    mjwarp.com_pos(m, d)
    mjwarp.com_vel(m, d)

  def __call__(self):
    sim = self.sim
    with wp.ScopedDevice(sim.wp_device):
      if not sim.use_cuda_graph:
        return self._run()
      # mjlab recaptures its graphs when it replaces model arrays.
      if self.graph is None or self.source is not sim.step_graph:
        with wp.ScopedCapture() as capture:
          self._run()
        self.graph, self.source = capture.graph, sim.step_graph
      wp.capture_launch(self.graph)


class SnowAction(ActionTerm):
  """Applies the snow model and tracks rider state (air time, rotation, landing)."""

  cfg: SnowActionCfg

  def __init__(self, cfg: SnowActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n, dev = self.num_envs, self.device
    self.park = Park(cfg.park, dev)
    if len(cfg.dynamics_ranges) != 3 or not all(0 <= x < 1 for x in cfg.dynamics_ranges):
      raise ValueError("Expected three dynamics ranges in [0, 1)")
    self.dynamics = torch.zeros(n, 3, device=dev)
    self.dynamics_ranges = torch.tensor(cfg.dynamics_ranges, device=dev)
    self._snow_graph = None
    self._warmup = 3
    self.model = SnowModel(cfg.board, cfg.snow, self.park, dev)
    self.board_id = self._entity.find_bodies("board")[0]
    self.ankle_id = self._entity.find_bodies("right_ankle_roll_link")[0]
    self.ankle_offset = torch.tensor(_foot_in_board("right", cfg.board)[0],
                                     dtype=torch.float32, device=dev)
    self.invalid_contact = torch.zeros(n, dtype=torch.bool, device=dev)
    self.contact_faults = None  # Optional evaluation diagnostics only.
    self.focus = None
    self.last_clean = torch.zeros_like(self.invalid_contact)
    self.pelvis_id = self._entity.find_bodies("pelvis")[0]
    self.refresh = PoseRefresh(env.sim)
    self.air_drag = RiderDrag(env.sim.mj_model, self._entity, dev)
    self.wrench_ids = torch.cat([torch.tensor(self.board_id, device=dev), self.air_drag.ids])
    self._raw = torch.zeros(n, 0, device=dev)

    self.reference = ReferenceLibrary(
      self._entity.joint_names, dev, cfg.reference_files
    )
    self.clip = torch.zeros(n, dtype=torch.long, device=dev)
    """Row in the reference tables (clip and variant)."""
    names = self._entity.geom_names
    hands = [names.index(f"{side}_hand_collision") for side in ("left", "right")]
    self.hand_ids = torch.tensor(hands, device=dev)
    self.grab_time = torch.zeros(n, device=dev)
    self.since_landing = torch.zeros(n, device=dev)

    self.normal_force = torch.zeros(n, device=dev)
    self.command_time = torch.zeros(n, device=dev)
    self.air_time = torch.zeros(n, device=dev)
    self.ground_time = torch.zeros(n, device=dev)
    self.rotation = torch.zeros(n, 2, device=dev)
    """Turns completed in the current flight: (spin about the slope normal, flip over the nose)."""
    self.trick = torch.zeros(n, 2, device=dev)
    """Commanded turns, same convention. Backflips are negative."""
    self.trick_done = torch.zeros(n, dtype=torch.bool, device=dev)
    self.just_landed = torch.zeros(n, dtype=torch.bool, device=dev)
    self.landed_air_time = torch.zeros(n, device=dev)
    self.landed_error = torch.zeros(n, device=dev)
    self.landed_align = torch.zeros(n, device=dev)
    self.progress = torch.zeros(n, device=dev)
    self.lane = torch.zeros(n, dtype=torch.long, device=dev)
    self.trick_idx = torch.zeros(n, dtype=torch.long, device=dev)
    self._bin_return: torch.Tensor | None = None
    self._bin_hist: torch.Tensor | None = None
    self._bin_max: float = 1.0
    self.speed_target = torch.zeros(n, device=dev)
    self.offset_target = torch.zeros(n, device=dev)
    self.yaw_target = torch.zeros(n, device=dev)
    self._offset_timer = torch.zeros(n, device=dev)

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  # State queries.

  @property
  def board_pos(self) -> torch.Tensor:
    return self._entity.data.body_link_pos_w[:, self.board_id[0]]

  @property
  def board_quat(self) -> torch.Tensor:
    return self._entity.data.body_link_quat_w[:, self.board_id[0]]

  @property
  def board_vel(self) -> torch.Tensor:
    return self._entity.data.body_com_lin_vel_w[:, self.board_id[0]]

  def board_axis(self, i: int) -> torch.Tensor:
    e = torch.zeros(self.num_envs, 3, device=self.device)
    e[:, i] = 1.0
    return rotate(self.board_quat, e)

  @property
  def airborne(self) -> torch.Tensor:
    return self.air_time > 0.06

  @property
  def remaining(self) -> torch.Tensor:
    """Turns still to do before landing."""
    left = self.trick - torch.where(self.airborne[:, None], self.rotation, 0.0)
    return torch.where(self.trick_done[:, None], 0.0, left)

  @property
  def lateral_error(self) -> torch.Tensor:
    target = self.park.lane_y(self.lane) + self.offset_target
    return target - self.board_pos[:, 1]

  @property
  def alignment(self) -> torch.Tensor:
    """|cos| of the angle between the board and its horizontal velocity."""
    nose, v = self.board_axis(0)[:, :2], self.board_vel[:, :2]
    denom = nose.norm(dim=-1) * v.norm(dim=-1)
    return ((nose * v).sum(-1).abs() + 0.1) / (denom + 0.1)

  @property
  def flight_progress(self) -> torch.Tensor:
    """Fraction of the flight completed, from a ballistic estimate of touchdown."""
    data = self._entity.data
    p, v = data.root_link_pos_w, data.root_link_lin_vel_w
    h, slope = self.park.base(p[:, 0], self.lane)
    drop = (p[:, 2] - h - 0.74).clamp(min=0.0)
    climb = v[:, 2] - v[:, 0] * slope
    left = (climb + torch.sqrt(climb**2 + 2 * G * drop + 1e-6)).clamp(min=0.0) / G
    # The landing can be steeper than the snow below: aim again at where that lands.
    for _ in range(2):
      ahead = p[:, 0] + v[:, 0] * left
      fall = (p[:, 2] - 0.74 - self.park.base(ahead, self.lane)[0]).clamp(min=0.0)
      # Touchdown at that height.
      left = (v[:, 2] + torch.sqrt(v[:, 2] ** 2 + 2 * G * fall + 1e-6)).clamp(min=0.0) / G
    return self.air_time / (self.air_time + left).clamp(min=1e-3)

  @property
  def phase(self) -> torch.Tensor:
    """Reference phase: 0-1 approach, 1-2 flight, 2-3 landing (see reference.py)."""
    c = self.cfg
    to_lip = c.park.lip_x - self.board_pos[:, 0]
    approach = (1 - to_lip / c.approach_length).clamp(0.0, 1.0)
    # Past the lip without a jump: go back to the riding stance.
    phase = torch.where(to_lip < -1.0, 3.0, approach)
    phase = torch.where(self.airborne & (to_lip < 0.3), 1 + self.flight_progress, phase)
    landed = (2 + self.since_landing / c.recovery_time).clamp(max=3.0)
    phase = torch.where(self.trick_done, landed, phase)
    return torch.where(self.park._H[self.lane] > 0, phase, 0.0)

  @property
  def reference_joint_pos(self) -> torch.Tensor:
    return self.reference.sample(self.reference.joint_pos, self.clip, self.phase)

  @property
  def has_grab(self) -> torch.Tensor:
    return self.reference.grab_hand[self.clip] >= 0

  @property
  def grab_wanted(self) -> torch.Tensor:
    """0 to 1: how much the hand should be on the board now."""
    w = self.reference.sample(self.reference.grab_weight, self.clip, self.phase)[:, 0]
    return torch.where(self.airborne & ~self.trick_done, w, 0.0)

  @property
  def grab_offset(self) -> torch.Tensor:
    """From the grabbing hand to its grab point, in the board frame. Zero without a grab."""
    hand = self.reference.grab_hand[self.clip]
    rows = torch.arange(self.num_envs, device=self.device)
    pos = self._entity.data.geom_pos_w[:, self.hand_ids][rows, hand.clamp(min=0)]
    q = self.board_quat
    inverse = torch.cat([q[:, :1], -q[:, 1:]], -1)
    local = rotate(inverse, pos - self.board_pos)
    offset = self.reference.grab_point[self.clip] - local
    return torch.where(self.has_grab[:, None], offset, 0.0)

  @property
  def grab_ok(self) -> torch.Tensor:
    """The grab was held long enough, or the trick has none."""
    return ~self.has_grab | (self.grab_time + 1e-6 >= self.cfg.min_grab_time)

  # Stepping.

  def process_actions(self, actions: torch.Tensor) -> None:
    self.command_time = self.command_time + self._env.step_dt
    if self._snow_graph is None:
      self.just_landed = torch.zeros_like(self.just_landed)
      self.progress = torch.zeros_like(self.progress)
    else:
      self.just_landed.zero_()
      self.progress.zero_()
    if self.cfg.offset_resample_s is not None:
      timer = self._offset_timer + self._env.step_dt
      due = timer > self.cfg.offset_resample_s
      new = torch.empty_like(self.offset_target).uniform_(*self.cfg.lane_offset_range)
      self.offset_target = torch.where(due, new, self.offset_target)
      self._offset_timer = torch.where(due, 0.0, timer)

  def apply_actions(self) -> None:
    self.refresh()
    if not self.cfg.cuda_graph or not self.dynamics.is_cuda:
      wrench = self._apply_snow()
    elif self._warmup:
      self._warmup -= 1
      wrench = self._apply_snow()
    else:
      if self._snow_graph is None:
        self._capture_snow()
      wrench = self._replay_snow()
    self._write_wrench(wrench)

  def _replay_snow(self):
    self._snow_graph.replay()
    return self._captured_wrench

  def _write_wrench(self, wrench):
    # mjlab publishes on Warp's stream, outside the PyTorch capture.
    self._entity.write_external_wrench_to_sim(*wrench, body_ids=self.wrench_ids)

  # These are the attributes rebound during a single physics substep. Real
  # resets write into the same allocations. Imagination stays differentiable.
  _tracked = (
    "normal_force", "invalid_contact", "grab_time", "ground_time", "rotation",
    "progress", "just_landed", "trick_done", "since_landing", "landed_air_time",
    "landed_error", "landed_align", "air_time",
  )

  def _capture_snow(self):
    # Capture the fixed-size tensor work only. The simulator refresh and
    # variable-size episode resets stay outside this graph.
    step = copy.copy(self)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.device(self.dynamics.device), torch.cuda.graph(graph):
      self._captured_wrench = step._apply_snow()
      for key in self._tracked:
        getattr(self, key).copy_(getattr(step, key))
    self._snow_graph = graph

  def _apply_snow(self):
    data = self._entity.data
    com = data.body_com_pos_w[:, self.board_id[0]]
    ang = data.body_com_ang_vel_w[:, self.board_id[0]]
    force, torque, fn = self.model(
      self.board_pos, self.board_quat, com, self.board_vel, ang, self.dynamics
    )
    drag, moment = self.air_drag(data, self.cfg.snow.drag * (1 + self.dynamics[:, 2:3]))
    wrench = (
      torch.cat([force[:, None], drag], 1),
      torch.cat([torque[:, None], moment], 1),
    )
    self.normal_force = fn
    self._track(fn, ang)
    return wrench

  @property
  def binding_gap(self):
    actual = self._entity.data.body_link_pos_w[:, self.ankle_id[0]]
    target = self.board_pos + rotate(self.board_quat, self.ankle_offset.to(actual).expand_as(actual))
    return (actual - target).norm(dim=-1)

  @property
  def aligned_landing(self):
    return self.landed_align >= self.cfg.min_landing_align

  @property
  def valid_landing(self):
    return (self.trick_done & ~self.invalid_contact & (self.landed_error < 0.15)
            & self.aligned_landing & self.grab_ok)

  @property
  def clean(self):
    return self.valid_landing & (self.since_landing >= 0.5)

  def _check_contact(self, fn):
    points = self.model.outline.to(self.board_pos).expand(len(fn), -1, -1)
    p = self.board_pos[:, None] + rotate(self.board_quat[:, None], points)
    h, normal = self.park.surface(p[..., 0], p[..., 1])
    depth = (h - p[..., 2]) * normal[..., 2]
    cos = (self.board_axis(2)[:, None] * normal).sum(-1)
    # Ignore near-vertical kicker cliff walls (n_z < 0.5) where a 1 mm nose overhang past
    # lip_x on takeoff flips the surface normal by ~90 deg.
    bad_tilt = ((depth > 0) & (normal[..., 2] >= 0.5) & (cos < self.cfg.min_base_cos)).any(-1)
    deep = depth.amax(-1) > self.cfg.max_depth
    tilted = (fn > 20) & bad_tilt
    loose = self.binding_gap > self.cfg.max_binding_gap
    self.invalid_contact = self.invalid_contact | deep | tilted | loose
    if getattr(self, "contact_faults", None) is not None:
      self.contact_faults.logical_or_(torch.stack((deep, tilted, loose), -1))

  def _track_grab(self, holding, dt):
    # Latch the first uninterrupted hold. A release before then loses the streak.
    streak = torch.where(holding, self.grab_time + dt, 0.0)
    self.grab_time = torch.where(self.grab_ok, self.grab_time, streak)

  def _track(self, fn: torch.Tensor, ang: torch.Tensor) -> None:
    dt = self._env.physics_dt
    self._check_contact(fn)
    holding = (self.grab_offset.norm(dim=-1) < self.cfg.grab_radius) & (self.grab_wanted > 0.5)
    self._track_grab(holding & (fn <= 1.0), dt)
    contact = fn > 1.0
    first_touch = contact & (self.ground_time == 0) & ~self.trick_done
    self.ground_time = torch.where(contact, self.ground_time + dt, 0.0)
    # Brief touches do not end a flight.
    ended = self.ground_time > 0.03
    before = (self.trick - self.rotation).abs().sum(-1)
    up = self.park.base_normal(self.board_pos[:, 0], self.lane)
    rate = torch.stack([(ang * up).sum(-1), ang[:, 1]], -1) / (2 * math.pi)
    # Debounce the landing verdict, but never credit time or turns on snow.
    self.rotation = self.rotation + torch.where(contact[:, None], 0.0, rate * dt)
    after = (self.trick - self.rotation).abs().sum(-1)
    self.progress = self.progress + torch.where(
      self.airborne & ~self.trick_done, before - after, 0.0
    )

    landed = ended & (self.air_time > self.cfg.min_jump_time) & ~self.trick_done
    self.just_landed = self.just_landed | landed
    self.trick_done = self.trick_done | landed
    self.since_landing = self.since_landing + torch.where(self.trick_done, dt, 0.0)
    self.landed_air_time = torch.where(landed, self.air_time, self.landed_air_time)
    self.landed_error = torch.where(landed, after, self.landed_error)
    # Measure switch and forward landings in the slope plane, before
    # friction can turn the board or redirect the rider during confirmation.
    nose, v = self.board_axis(0), self.board_vel
    nose = nose - (nose * up).sum(-1, keepdim=True) * up
    v = v - (v * up).sum(-1, keepdim=True) * up
    denom = nose.norm(dim=-1) * v.norm(dim=-1)
    align = (nose * v).sum(-1).abs() / denom.clamp_min(0.1)
    candidate = first_touch & (self.air_time > self.cfg.min_jump_time)
    self.landed_align = torch.where(candidate, align, self.landed_align)

    flight = torch.where(contact, self.air_time, self.air_time + dt)
    self.air_time = torch.where(ended, 0.0, flight)
    self.rotation = torch.where(ended[:, None], 0.0, self.rotation)

  def begin_episode(self, ids: torch.Tensor, lane, clip, trick, rotation, air_time) -> None:
    """Called by the reset event, which owns all per-episode sampling."""
    self.lane[ids], self.clip[ids], self.trick[ids] = lane, clip, trick
    self.rotation[ids], self.air_time[ids] = rotation, air_time
    for buf in (self.normal_force, self.ground_time, self.landed_air_time, self.progress,
                self.landed_error, self.landed_align, self._offset_timer,
                self.since_landing, self.grab_time):
      buf[ids] = 0.0
    self.invalid_contact[ids] = False
    if self.contact_faults is not None:
      self.contact_faults[ids] = False
    self.trick_done[ids] = False
    self.just_landed[ids] = False
    n = len(ids)
    u = lambda r: torch.empty(n, device=self.device).uniform_(*r)  # noqa: E731
    if self.cfg.randomize_physics:
      self.dynamics[ids] = torch.empty(n, 3, device=self.device).uniform_(-1, 1) * self.dynamics_ranges
    else:
      self.dynamics[ids] = 0
    self.speed_target[ids] = u(self.cfg.speed_range)
    self.offset_target[ids] = u(self.cfg.lane_offset_range)
    self.yaw_target[ids] = 0.0


def snow(env: ManagerBasedRlEnv) -> SnowAction:
  return env.action_manager.get_term("snow")  # type: ignore[return-value]


def _axis_quat(angle: torch.Tensor, axis: tuple[float, float, float]) -> torch.Tensor:
  a = torch.tensor(axis, device=angle.device).expand(len(angle), 3)
  return quat_from_angle_axis(angle, a)


def trick_quat(turns: torch.Tensor) -> torch.Tensor:
  """Rotation after (spin, flip) turns about one fixed axis, in the slope frame."""
  axis = torch.stack([torch.zeros_like(turns[:, 0]), turns[:, 1], turns[:, 0]], -1)
  size = axis.norm(dim=-1, keepdim=True)
  up = torch.tensor([0.0, 0.0, 1.0], device=turns.device)
  axis = torch.where(size > 1e-6, axis / size.clamp(min=1e-6), up)
  return quat_from_angle_axis(2 * math.pi * size[:, 0], axis)


##
# Events.
##


def _log_and_promote(env, s: SnowAction, ids, lanes, curriculum) -> torch.Tensor:
  """Log finished episodes and choose each env's next lane."""
  lo, hi = lanes
  lane = torch.randint(lo, hi + 1, (len(ids),), device=env.device)
  started = env.episode_length_buf[ids] > 0
  if not started.any():
    return torch.full_like(lane, lo) if curriculum else lane
  fell = env.termination_manager.terminated[ids]
  jumped = s.landed_air_time[ids] > 0
  clean = s.clean[ids] & ~fell
  s.last_clean[ids] = clean & started
  if s.contact_faults is not None:
    s.last_faults[ids, :3] = s.contact_faults[ids]
    s.last_faults[ids, 3:] = torch.stack((
      ~jumped, jumped & ~(s.landed_error[ids] < 0.15), ~s.grab_ok[ids],
      jumped & (s.since_landing[ids] < 0.5), fell, jumped & ~s.aligned_landing[ids],
    ), -1)
  mean = lambda x: x[started].float().mean().item()  # noqa: E731
  log = env.extras.setdefault("log", {})
  log["Snow/fall_rate"] = mean(fell)
  log["Snow/jump_rate"] = mean(jumped)
  log["Snow/invalid_contact"] = mean(s.invalid_contact[ids])
  log["Snow/trick_success"] = mean(clean)
  grabs = s.has_grab[ids] & jumped & started
  if grabs.any():
    log["Snow/grab_success"] = s.grab_ok[ids][grabs].float().mean().item()
  log["Snow/lane"] = s.lane[ids].float().mean().item()
  if (jumped & started).any():
    log["Snow/air_time"] = s.landed_air_time[ids][jumped & started].mean().item()
  if not curriculum:
    return lane
  up = clean if hi > 0 else ~fell
  level = s.lane[ids] + torch.where(up, 1, torch.where(fell, -1, 0))
  # Envs that beat the biggest kicker go back to a random lane.
  return torch.where(level > hi, lane, level.clamp(min=lo))


def _pick_tricks(
  env: ManagerBasedRlEnv, s: SnowAction, ids: torch.Tensor,
  fits: torch.Tensor, return_sampling: bool,
) -> torch.Tensor:
  """Choose a trick per env, optionally biased toward low-return tricks (SuperMimic D.1)."""
  k, dev = fits.shape[1], env.device
  if not return_sampling or k == 1:
    pick = torch.multinomial(fits.float(), 1)[:, 0]
    s.trick_idx[ids] = pick
    return pick
  if s._bin_return is None or len(s._bin_return) != k:
    s._bin_return = torch.zeros(k, device=dev)
    s._bin_hist = torch.full((k,), 1.0 / k, device=dev)
    s._bin_max = 1.0
  started = env.episode_length_buf[ids] > 0
  if started.any():
    done_ids = ids[started]
    ret = sum(v[done_ids] for v in env.reward_manager._episode_sums.values())
    s._bin_max = max(s._bin_max, float(ret.max().item()))
    b = s.trick_idx[done_ids]
    counts = torch.zeros(k, device=dev).scatter_add_(0, b, torch.ones_like(ret))
    sums = torch.zeros(k, device=dev).scatter_add_(0, b, ret)
    hit = counts > 0
    batch_mean = sums / counts.clamp(min=1.0)
    s._bin_return = torch.where(hit, 0.9 * s._bin_return + 0.1 * batch_mean, s._bin_return)
    w_all = torch.softmax((-25.0 * s._bin_return / s._bin_max).clamp(-50.0, 50.0), dim=0)
    s._bin_hist = 0.99 * s._bin_hist + 0.01 * w_all
  f = fits.float()
  p_uni = f / f.sum(-1, keepdim=True)
  logits = (-25.0 * s._bin_return / s._bin_max).clamp(-50.0, 50.0)[None].expand_as(f)
  p_soft = torch.softmax(logits.masked_fill(~fits, float("-inf")), dim=-1)
  h = s._bin_hist[None] * f
  h_sum = h.sum(-1, keepdim=True)
  p_hist = torch.where(h_sum > 0, h / h_sum.clamp(min=1e-12), p_uni)
  probs = 0.5 * p_uni + 0.4 * p_soft + 0.1 * p_hist
  pick = torch.multinomial(probs, 1)[:, 0]
  s.trick_idx[ids] = pick
  return pick


def reset_rider(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  lanes: tuple[int, int] = (0, 0),
  curriculum: bool = False,
  tricks: tuple[str, ...] = ("straight",),
  x_range: tuple[float, float] = (0.0, 2.0),
  speed_range: tuple[float, float] = (1.0, 4.0),
  switch_prob: float = 0.25,
  midair_prob: float = 0.0,
  joint_noise: float = 0.05,
  return_sampling: bool = True,
  balanced_eval: bool = False,
  sweep_variants: bool = False,
) -> None:
  """Place the rider on the slope, or part-way through a jump.

  Mid-air starts follow the ballistic path off the lane's kicker, in the reference pose
  for that point of the flight and with a matching share of the trick already done, so
  landings are practised before takeoffs work.

  Tricks are names from tricks.TRICKS, drawn evenly from those the lane's kicker is big
  enough for. Each episode also draws one of the clip's variants.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n, dev = len(env_ids), env.device
  s, asset = snow(env), env.scene["robot"]
  park, c = s.park, s.cfg.park
  u = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)  # noqa: E731

  lane = _log_and_promote(env, s, env_ids, lanes, curriculum)
  pool = [TRICKS[name] for name in tricks]
  fits = lane[:, None] >= torch.tensor([t.lane for t in pool], device=dev)
  # Lanes too small for every trick (or without a kicker) get the easiest one.
  easiest = min(range(len(pool)), key=lambda i: pool[i].lane)
  fits[:, easiest] |= ~fits.any(-1)
  if balanced_eval:
    if lanes[0] < max(t.lane for t in pool) or return_sampling or midair_prob:
      raise ValueError("Balanced evaluation requires full starts and a lane fitting all tricks")
    pick = env_ids % len(pool)
    s.trick_idx[env_ids] = pick
  else:
    pick = _pick_tricks(env, s, env_ids, fits, return_sampling)
  if sweep_variants and not balanced_eval:
    raise ValueError("Variant sweep requires balanced evaluation")
  variant = (env_ids // len(pool)) % VARIANTS if sweep_variants else torch.randint(VARIANTS, (n,), device=dev)
  y = park.lane_y(lane) + u(-0.4, 0.4)

  # On-snow start.
  x = u(*x_range)
  speed = u(*speed_range)
  _, slope = park.base(x)
  theta = -torch.atan(slope)
  vel = torch.stack([speed * theta.cos(), torch.zeros_like(x), -speed * theta.sin()], -1)
  lift = torch.full_like(x, -0.005)
  ang = torch.zeros(n, 3, device=dev)
  rotation = torch.zeros(n, 2, device=dev)
  air_time = torch.zeros(n, device=dev)

  # Mid-air start.
  air = (torch.rand(n, device=dev) < midair_prob) & (park._H[lane] > 0)
  vx = u(6.0, 8.5)
  z_lip, vz0, flight = park.flight(vx, lane)
  frac = u(0.05, 0.85)
  if not balanced_eval and s.focus is not None:
    if s.focus.tricks != tuple(tricks) or lanes[0] < max(t.lane for t in pool):
      raise ValueError("Failure starts require the same trick order and a lane fitting every trick")
    pick, variant, air, frac = s.focus.sample(pick, variant, air, frac)
    s.trick_idx[env_ids] = pick
  trick = torch.tensor([(t.spin, t.flip) for t in pool], device=dev)[pick]
  clip = torch.tensor([CLIPS.index(t.clip) for t in pool], device=dev)[pick] * VARIANTS
  clip = clip + variant
  t = frac * flight
  x = torch.where(air, c.lip_x + 0.3 + vx * t, x)
  below, slope = park.base(x, lane)
  theta = torch.where(air, -torch.atan(slope), theta)
  above = z_lip + vz0 * t - G * t * t / 2 - below
  lift = torch.where(air, above.clamp(min=0.05), lift)
  vz = vz0 - G * t
  vel = torch.where(air[:, None], torch.stack([vx, torch.zeros_like(x), vz], -1), vel)
  rotation = torch.where(air[:, None], trick * frac[:, None], rotation)
  rate = 2 * math.pi * trick / flight.clamp(min=1e-3)[:, None]
  spin_axis = park.base_normal(x, lane)
  flip_axis = torch.tensor([0.0, 1.0, 0.0], device=dev)
  ang = torch.where(air[:, None], rate[:, :1] * spin_axis + rate[:, 1:] * flip_axis, ang)
  air_time = torch.where(air, t, air_time)

  # Pelvis pose: stance pose on the slope, then rotated about the pelvis by the trick.
  root = asset.data.default_root_state[env_ids].clone()
  ref = s.reference
  at = lambda table: ref.sample(table, clip, 1 + frac)  # noqa: E731
  ref_quat = at(ref.pelvis_quat)
  ref_quat = ref_quat / ref_quat.norm(dim=-1, keepdim=True)
  root[:, :3] = torch.where(air[:, None], at(ref.pelvis_pos), root[:, :3])
  root[:, 3:7] = torch.where(air[:, None], ref_quat, root[:, 3:7])
  switch = (torch.rand(n, device=dev) < switch_prob).float() * math.pi
  q_pitch, q_switch = _axis_quat(theta, (0.0, 1.0, 0.0)), _axis_quat(switch, (0.0, 0.0, 1.0))
  q_slope = quat_mul(q_pitch, q_switch)
  h = torch.where(air, below, park.height(x, y))
  pos = torch.stack([x, y, h + lift], -1) + rotate(q_slope, root[:, :3])
  # The trick turns in the slope frame, so every landing lines up with the snow.
  quat = quat_mul(quat_mul(q_pitch, trick_quat(rotation)), quat_mul(q_switch, root[:, 3:7]))
  asset.write_root_link_pose_to_sim(torch.cat([pos, quat], -1), env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(torch.cat([vel, ang], -1), env_ids=env_ids)

  # Legs start exactly in the bindings; only free joints get noise.
  q = torch.where(
    air[:, None], at(ref.reset_joint_pos), asset.data.default_joint_pos[env_ids]
  )
  free = [i for i, name in enumerate(asset.joint_names)
          if not any(k in name for k in ("hip", "knee", "ankle"))]
  q[:, free] += torch.empty(n, len(free), device=dev).uniform_(-joint_noise, joint_noise)
  asset.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
  s.begin_episode(env_ids, lane, clip, trick, rotation, air_time)
  # For practice resets choose the command first and initialize the rider to match.
  s.command_time[env_ids] = torch.where(air, s.cfg.takeoff_s + frac * s.cfg.flight_s, 0.0)


##
# Observations.
##


def rider_command(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Speed target, lateral error, turns left to do (spin, flip), trick finished."""
  s = snow(env)
  return torch.cat(
    [s.speed_target[:, None] / 5, s.lateral_error.clamp(-3, 3)[:, None],
     s.remaining, s.trick_done[:, None].float()], -1
  )


def board_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Board attitude relative to the snow, heading, clearance, load and air state."""
  s = snow(env)
  pos = s.board_pos
  h, n = s.park.surface(pos[:, 0], pos[:, 1])
  nose, heel = s.board_axis(0), s.board_axis(1)
  return torch.stack(
    [(nose * n).sum(-1), (heel * n).sum(-1), (s.board_axis(2) * n).sum(-1),
     nose[:, 0], nose[:, 1], (pos[:, 2] - h).clamp(-0.5, 2.0),
     s.normal_force.clamp(max=2000.0) / 400, s.air_time.clamp(max=2.0),
     s.board_vel[:, 0] / 5, s.board_vel[:, 1] / 5, s.board_vel[:, 2] / 5], -1
  )


def terrain_preview(
  env: ManagerBasedRlEnv,
  distances: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0),
) -> torch.Tensor:
  """Surface height ahead, relative to the plain slope under those points."""
  s = snow(env)
  x = s.board_pos[:, :1] + torch.tensor(distances, device=env.device)
  y = s.board_pos[:, 1:2].expand_as(x)
  return s.park.height(x, y) - s.park.base(x)[0]


def reference_state(
  env: ManagerBasedRlEnv,
  lookahead: tuple[float, ...] = (0.0, 0.08, 0.16, 0.25, 0.35),
) -> torch.Tensor:
  """Requested turns and five pose commands. Only the external clock advances them."""
  s = snow(env)
  c = s.cfg
  default = env.scene["robot"].data.default_joint_pos
  if not c.play_reference:
    return torch.cat([torch.zeros_like(s.trick), *[torch.zeros_like(default) for _ in lookahead]], -1)
  elapsed = s.command_time - c.takeoff_s
  phase = ((1 + elapsed / c.windup_s).clamp(0, 1)
           + (elapsed / c.flight_s).clamp(0, 1)
           + ((elapsed - c.flight_s) / c.recovery_time).clamp(0, 1))
  frames = [
    s.reference.sample(s.reference.joint_pos, s.clip, (phase + dt).clamp(max=3)) - default
    for dt in lookahead
  ]
  return torch.cat([s.trick, *frames], -1)


def heading_error(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Onboard IMU heading relative to commanded downhill heading: (sin dyaw, cos dyaw)."""
  s = snow(env)
  q = env.scene["robot"].data.body_link_quat_w[:, s.pelvis_id].squeeze(1)
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                    1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  dyaw = yaw - s.yaw_target
  return torch.stack([dyaw.sin(), dyaw.cos()], -1)


def grab_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """How much to be grabbing now, and the way from the hand to the grab point."""
  s = snow(env)
  return torch.cat([s.grab_wanted[:, None], s.grab_offset], -1)


##
# Rewards.
##


def reference_pose(env: ManagerBasedRlEnv, std: float = 0.35) -> torch.Tensor:
  """Match the clip's joint positions at the current phase."""
  err = env.scene["robot"].data.joint_pos - snow(env).reference_joint_pos
  return torch.exp(-(err**2).mean(-1) / std**2)


def reference_rotation(env: ManagerBasedRlEnv, std: float = 0.12) -> torch.Tensor:
  """In flight, turn at a steady rate that finishes the trick at touchdown."""
  s = snow(env)
  target = s.trick * s.flight_progress[:, None]
  err = (s.rotation - target).norm(dim=-1)
  flying = s.airborne & ~s.trick_done
  return torch.where(flying, torch.exp(-((err / std) ** 2)), 0.0)


def air_action_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared change of the raw action in flight, where nothing else damps it."""
  s, m = snow(env), env.action_manager
  return (m.action - m.prev_action).square().sum(-1) * (s.airborne & ~s.trick_done)


def grab(env: ManagerBasedRlEnv, std: float = 0.10, wide_std: float = 0.35) -> torch.Tensor:
  """Bring the hand to the board while the clip holds its grab (two-scale funnel)."""
  s = snow(env)
  d = s.grab_offset.norm(dim=-1)
  return s.grab_wanted * (0.5 * torch.exp(-((d / wide_std) ** 2)) + 0.5 * torch.exp(-((d / std) ** 2)))


def _torso_up(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Cosine between the torso's up axis and the slope normal."""
  asset = env.scene["robot"]
  q = asset.data.body_link_quat_w[:, asset.body_names.index("torso_link")]
  up = torch.zeros(env.num_envs, 3, device=env.device)
  up[:, 2] = 1.0
  return (rotate(q, up) * snow(env).park.base_normal(snow(env).board_pos[:, 0], snow(env).lane)).sum(-1)


def speed_tracking(env: ManagerBasedRlEnv, std: float = 2.0) -> torch.Tensor:
  s = snow(env)
  return torch.exp(-(((s.board_vel[:, 0] - s.speed_target) / std) ** 2))


def downhill_speed(env: ManagerBasedRlEnv, cap: float = 9.0) -> torch.Tensor:
  return snow(env).board_vel[:, 0].clamp(0.0, cap) / cap


def lane_tracking(env: ManagerBasedRlEnv, std: float = 0.8) -> torch.Tensor:
  return torch.exp(-((snow(env).lateral_error / std) ** 2))


def board_alignment(env: ManagerBasedRlEnv) -> torch.Tensor:
  s = snow(env)
  return torch.where(s.airborne, 0.0, s.alignment)


def upright_on_snow(env: ManagerBasedRlEnv, std: float = 0.5) -> torch.Tensor:
  tilt = 1 - _torso_up(env)
  return torch.where(snow(env).airborne, 0.0, torch.exp(-tilt / std**2))


def stance(env: ManagerBasedRlEnv, std: float = 0.5) -> torch.Tensor:
  d = env.scene["robot"].data
  return torch.exp(-((d.joint_pos - d.default_joint_pos) ** 2).mean(-1) / std**2)


def snow_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (~snow(env).airborne).float()


def trick_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Turns gained towards the target this step (negative when moving away)."""
  return snow(env).progress


def landing(
  env: ManagerBasedRlEnv, turn_std: float = 0.12, air_time_cap: float = 1.2
) -> torch.Tensor:
  """One-off bonus: longer flights with the right rotation and a board that points
  where it is going."""
  s = snow(env)
  score = torch.exp(-((s.landed_error / turn_std) ** 2)) * s.landed_align**2
  upright = _torso_up(env).clamp(min=0.0)
  air = 0.5 + s.landed_air_time.clamp(max=air_time_cap)
  return torch.where(s.just_landed & ~s.invalid_contact, score * upright * air, 0.0)


def rode_away(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Per-step reward for staying up after a correctly landed trick."""
  s = snow(env)
  return (s.valid_landing & (s.ground_time > 0)).float()


##
# Terminations.
##


class BodyInSnow:
  """The rider fell: a body part other than the board reached the snow."""

  PARTS = {
    "head_collision": 0.06, "torso_collision": 0.09, "pelvis_collision": 0.07,
    "left_hand_collision": 0.035, "right_hand_collision": 0.035,
    "left_elbow_yaw_collision": 0.035, "right_elbow_yaw_collision": 0.035,
    "left_thigh_collision": 0.055, "right_thigh_collision": 0.055,
  }

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    names = env.scene["robot"].geom_names
    self.ids = torch.tensor([names.index(p) for p in self.PARTS], device=env.device)
    self.radii = torch.tensor(list(self.PARTS.values()), device=env.device)

  def margin(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Smallest gap between those parts and the snow (m)."""
    p = env.scene["robot"].data.geom_pos_w[:, self.ids]
    clearance = p[..., 2] - snow(env).park.height(p[..., 0], p[..., 1]) - self.radii
    return clearance.amin(-1)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    return self.margin(env) < 0.0


def lane_margin(env: ManagerBasedRlEnv, margin: float = 0.3) -> torch.Tensor:
  """Clearance for the entire rotating base plus a control-step travel buffer.

  Adjacent lanes can have different runout heights. Keep even a sideways tip
  away from that discontinuity between termination checks.
  """
  s = snow(env)
  dy = s.board_pos[:, 1] - s.park.lane_y(s.lane)
  return s.cfg.park.lane_width / 2 - s.model.radius - margin - dy.abs()


def left_lane(env: ManagerBasedRlEnv) -> torch.Tensor:
  return lane_margin(env) < 0.0


def finished(env: ManagerBasedRlEnv, x: float = 62.0) -> torch.Tensor:
  return snow(env).board_pos[:, 0] > x
