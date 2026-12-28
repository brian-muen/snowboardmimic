"""Learned dynamics, and imagined rollouts that reuse the task's own code.

Only the rider's dynamics are learned. Snow height, observations, rewards and falls are
computed exactly from the predicted state: `Imagination` presents that state to the
functions in mdp.py as if it were the simulator.

The method follows SuperMimic (arXiv 2610.28480), with exact terrain and task terms as in
XSoma (arXiv 2611.20452).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from mjlab.envs import mdp as emdp
from mjlab.utils.lab_api.math import quat_mul
from torch import nn

from . import mdp
from .snow import rotate

J = 29
STATE_DIM = 3 + 4 + 3 + 3 + J + J + 1
LOAD_SCALE = 400.0  # N
CHANGE_DIM = 12 + 2 * J + 1

# Per-episode rider bookkeeping, stored with every state (see SnowAction).
RIDER = (
  "invalid_contact", "air_time", "ground_time", "rotation", "trick", "trick_done", "landed_air_time",
  "landed_error", "landed_align", "lane", "clip", "speed_target", "offset_target",
  "yaw_target", "since_landing", "grab_time", "_offset_timer", "command_time", "dynamics",
)


def split(s: torch.Tensor):
  """Board position, rotation (wxyz), COM velocity, angular velocity (world frame),
  joint positions, joint velocities, snow load."""
  return s.split((3, 4, 3, 3, J, J, 1), dim=-1)


def _inv(q):
  return torch.cat([q[..., :1], -q[..., 1:]], -1)


def _exp(v):
  """Rotation vector to quaternion."""
  half = 0.5 * v
  # The epsilon keeps gradients finite at zero.
  a = (half.square().sum(-1, keepdim=True) + 1e-12).sqrt()
  return torch.cat([a.cos(), half * a.sin() / a], -1)


def _log(q):
  """Quaternion to rotation vector, for angles below pi."""
  q = torch.where(q[..., :1] < 0, -q, q)
  s = (q[..., 1:].square().sum(-1, keepdim=True) + 1e-12).sqrt()
  return 2 * torch.atan2(s, q[..., :1]) * q[..., 1:] / s


@dataclass
class _RobotData:
  body_link_pos_w: torch.Tensor
  body_link_quat_w: torch.Tensor
  geom_pos_w: torch.Tensor
  root_link_pos_w: torch.Tensor
  root_link_lin_vel_w: torch.Tensor
  projected_gravity_b: torch.Tensor
  imu_lin_vel: torch.Tensor
  imu_ang_vel: torch.Tensor
  joint_pos: torch.Tensor | None = None
  joint_vel: torch.Tensor | None = None
  default_joint_pos: torch.Tensor | None = None
  default_joint_vel: torch.Tensor | None = None
  soft_joint_pos_limits: torch.Tensor | None = None
  body_com_lin_vel_w: torch.Tensor | None = None


class Kinematics:
  """Differentiable forward kinematics of the rider, anchored at the board."""

  def __init__(self, env):
    m, robot, dev = env.sim.mj_model, env.scene["robot"], env.device
    t = lambda x: torch.tensor(x, device=dev, dtype=torch.float)  # noqa: E731
    ids = [m.body(f"robot/{n}").id for n in robot.body_names]
    local = {b: i for i, b in enumerate(ids)}
    self.nb = len(ids)
    self.pos, self.quat = t(m.body_pos[ids]), t(m.body_quat[ids])
    parent = [local.get(int(m.body_parentid[b]), -1) for b in ids]
    joint_of = {int(m.joint(f"robot/{n}").bodyid[0]): i for i, n in enumerate(robot.joint_names)}
    joint = [joint_of.get(b, -1) for b in ids]
    axes = [m.joint(f"robot/{n}").axis for n in robot.joint_names]
    self.axis = t([axes[j] if j >= 0 else [0.0, 0, 1] for j in joint])
    for n in robot.joint_names:
      if abs(m.joint(f"robot/{n}").pos).max() > 0:
        raise NotImplementedError("joints away from the body origin")
    self.pelvis, self.board = (robot.body_names.index(n) for n in ("pelvis", "board"))
    # Bodies grouped by depth, so each level is one batched operation.
    depth = [0] * self.nb
    for i in range(self.nb):
      p = i
      while p != self.pelvis:
        p, depth[i] = parent[p], depth[i] + 1
    long = lambda x: torch.tensor(x, device=dev, dtype=torch.long)  # noqa: E731
    self.levels = []
    for d in range(1, max(depth) + 1):
      b = [i for i in range(self.nb) if depth[i] == d]
      self.levels.append((long(b), long([parent[i] for i in b]), long([joint[i] for i in b])))
    order = [self.pelvis] + [i for b, _, _ in self.levels for i in b.tolist()]
    self.order = long([order.index(i) for i in range(self.nb)])
    # Parents by their place in the concatenated levels.
    self.levels = [(b, self.order[p], j) for b, p, j in self.levels]
    chain, b = [], self.board
    while b != self.pelvis:
      if joint[b] >= 0:
        chain.append((b, joint[b]))
      b = parent[b]
    self.chain_body, self.chain_joint = long([b for b, _ in chain]), long([j for _, j in chain])
    geoms = robot.indexing.geom_ids.tolist()
    self.geom_body = long([local[int(m.geom_bodyid[g])] for g in geoms])
    self.geom_pos = t(m.geom_pos[geoms])
    site = m.site("robot/imu_in_pelvis")
    self.imu_pos, self.imu_quat = t(site.pos), t(site.quat)
    self.board_com = t(m.body_ipos[ids[self.board]])

  def __call__(self, s: torch.Tensor):
    p, r, v, w, q, qd, _ = split(s)
    n = len(s)
    zero = torch.zeros(n, 1, device=s.device)
    angle = torch.cat([q, zero], -1)  # Index -1: bodies without a joint.
    pos = [torch.zeros(n, 1, 3, device=s.device)]
    quat = [torch.tensor([1.0, 0, 0, 0], device=s.device).expand(n, 1, 4)]
    for b, parent, j in self.levels:
      pp, pq = torch.cat(pos, 1)[:, parent], torch.cat(quat, 1)[:, parent]
      half = 0.5 * angle[:, j]
      turn = torch.cat([half.cos()[..., None], half.sin()[..., None] * self.axis[b]], -1)
      pos.append(pp + rotate(pq, self.pos[b].expand_as(pp)))
      quat.append(quat_mul(pq, quat_mul(self.quat[b].expand_as(turn), turn)))
    pos, quat = torch.cat(pos, 1)[:, self.order], torch.cat(quat, 1)[:, self.order]
    # Move the tree so that the board is where the state says.
    root_q = quat_mul(r, _inv(quat[:, self.board]))
    root_p = p - rotate(root_q, pos[:, self.board])
    rq = root_q[:, None].expand(-1, self.nb, -1)
    pos, quat = root_p[:, None] + rotate(rq, pos), quat_mul(rq, quat)
    # Pelvis velocity: the board's, minus what the left leg's joints add.
    axis = rotate(quat[:, self.chain_body], self.axis[self.chain_body].expand(n, -1, -1))
    spin = axis * qd[:, self.chain_joint, None]
    com = p + rotate(r, self.board_com.expand(n, 3))
    root_w = w - spin.sum(1)
    arm = com[:, None] - pos[:, self.chain_body]
    root_v = v - torch.cross(root_w, com - root_p, -1) - torch.cross(spin, arm, -1).sum(1)
    imu_q = quat_mul(root_q, self.imu_quat.expand(n, 4))
    lever = rotate(root_q, self.imu_pos.expand(n, 3))
    imu_v = root_v + torch.cross(root_w, lever, -1)
    gq = quat[:, self.geom_body]
    down = torch.tensor([0.0, 0, -1], device=s.device).expand(n, 3)
    return _RobotData(
      body_link_pos_w=pos, body_link_quat_w=quat,
      geom_pos_w=pos[:, self.geom_body] + rotate(gq, self.geom_pos.expand(n, -1, -1)),
      root_link_pos_w=root_p, root_link_lin_vel_w=root_v,
      projected_gravity_b=rotate(_inv(root_q), down),
      imu_lin_vel=rotate(_inv(imu_q), imu_v), imu_ang_vel=rotate(_inv(imu_q), root_w),
    )


def read_state(env) -> torch.Tensor:
  """The simulator's current state."""
  s, d = mdp.snow(env), env.scene["robot"].data
  w = d.body_com_ang_vel_w[:, s.board_id].squeeze(1)
  return torch.cat([
    s.board_pos, s.board_quat, s.board_vel, w, d.joint_pos, d.joint_vel,
    s.normal_force[:, None] / LOAD_SCALE], -1)


def read_rider(env) -> dict[str, torch.Tensor]:
  s = mdp.snow(env)
  return {k: getattr(s, k).clone() for k in RIDER}


def read_history(env) -> torch.Tensor:
  """Chronological noise-free history (B, L, hist_dim) of history-enabled obs terms."""
  terms = env.cfg.observations["critic"].terms
  bufs = env.observation_manager._group_obs_term_history_buffer["critic"]
  return torch.cat([bufs[k].buffer for k, t in terms.items() if t.history_length > 0], -1)


class Normalizer(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-2, max_count: float = 2e8):
    super().__init__()
    self.eps, self.max_count = eps, max_count
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.zeros(()))

  @torch.no_grad()
  def update(self, x, mask: torch.Tensor | None = None):
    if mask is None:
      if self.count >= self.max_count:
        return
      x = x.reshape(-1, x.shape[-1])
      n, mean, var = len(x), x.mean(0), x.var(0, unbiased=False)
      total, delta = self.count + n, mean - self.mean
      self.var.copy_(
        (self.var * self.count + var * n + delta**2 * self.count * n / total) / total)
      self.mean += delta * n / total
      self.count.copy_(total)
      return
    x = x.reshape(-1, x.shape[-1])
    m = mask.reshape(-1, 1).to(x.dtype)
    n = m.sum()
    denom = n.clamp(min=1.0)
    mean = (x * m).sum(0) / denom
    var = (((x - mean) ** 2) * m).sum(0) / denom
    total = (self.count + n).clamp(min=1.0)
    delta = mean - self.mean
    new_var = (self.var * self.count + var * n + delta**2 * self.count * n / total) / total
    new_mean = self.mean + delta * n / total
    do = (n > 0) & (self.count < self.max_count)
    self.var.copy_(torch.where(do, new_var, self.var))
    self.mean.copy_(torch.where(do, new_mean, self.mean))
    self.count.copy_(torch.where(do, self.count + n, self.count))

  @property
  def std(self):
    return (self.var + self.eps**2).sqrt()

  def forward(self, x):
    return (x - self.mean) / self.std


def mlp(sizes, act, norm: bool, last_gain: float | None = None) -> nn.Sequential:
  layers = []
  for a, b in zip(sizes[:-2], sizes[1:-1], strict=True):
    layers += [nn.Linear(a, b), *([nn.LayerNorm(b)] if norm else []), act()]
  last = nn.Linear(sizes[-2], sizes[-1])
  if last_gain is not None:
    nn.init.orthogonal_(last.weight, last_gain) if last_gain else nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
  return nn.Sequential(*layers, last)


class WorldModel(nn.Module):
  """Predicts the state one control step ahead, as changes in the board's frame."""

  def __init__(self, env, hidden=(2048, 2048, 2048)):
    super().__init__()
    s, term = mdp.snow(env), env.action_manager.get_term("joint_pos")
    self.park, self.snow_model, self.dt = s.park, s.model, env.step_dt
    # Weight of the new velocity over n semi-implicit substeps.
    n = env.cfg.decimation
    self.new_weight = (n + 1) / (2 * n)
    default = env.scene["robot"].data.default_joint_pos[0]
    one = torch.ones(J, device=env.device)
    self.register_buffer("default", default.clone())
    self.register_buffer("scale", torch.as_tensor(term.scale, device=env.device)[:1].flatten() * one)
    self.register_buffer("offset", torch.as_tensor(term.offset, device=env.device)[:1].flatten() * one)
    self.register_buffer("com", torch.tensor([0.0, 0.0, 0.02], device=env.device))
    dim = 3 + 3 + 6 + 3 * J + 2 * len(self.snow_model.points) + 3 + 6 + 1
    self.inputs, self.outputs = Normalizer(dim + 3), Normalizer(CHANGE_DIM, eps=1e-4)
    self.net = mlp([dim + 3, *hidden, CHANGE_DIM], nn.SiLU, norm=True, last_gain=0.0)
    self.to(env.device)

  def features(self, s, action, dynamics):
    p, r, v, w, q, qd, load = split(s)
    n, inv = len(s), _inv(r)
    e = torch.eye(3, device=s.device)
    # The slope breaks heading symmetry, so both "up" and "downhill" are inputs.
    up, ahead = rotate(inv, e[2].expand(n, 3)), rotate(inv, e[0].expand(n, 3))
    pts = self.snow_model.points
    x = p[:, None] + rotate(r[:, None], pts.expand(n, -1, -1))
    h, normal = self.park.surface(x[..., 0], x[..., 1])
    gap = x[..., 2] - h
    com = p + rotate(r, self.com.expand(n, 3))
    force, torque, _ = self.snow_model(p, r, com, v, w, dynamics)
    return torch.cat([
      up, ahead, rotate(inv, v), rotate(inv, w), q - self.default, qd,
      self.offset + self.scale * action - q,
      gap.clamp(-0.1, 0.5), torch.tanh(gap / 0.01),
      rotate(inv, normal[:, len(pts) // 2]),
      rotate(inv, force) / LOAD_SCALE, rotate(inv, torque) / 50, load, dynamics], -1)

  def _drift(self, s, v1, w1, qd1):
    """Movement explained by the velocities alone (origin, rotation, joints)."""
    _, r, v, w, _, qd, _ = split(s)
    a, b = self.dt * (1 - self.new_weight), self.dt * self.new_weight
    inv, lever = _inv(r), rotate(r, self.com.expand(len(s), 3))
    origin = lambda v, w: v - torch.cross(w, lever, -1)  # noqa: E731
    return (rotate(inv, a * origin(v, w) + b * origin(v1, w1)),
            rotate(inv, a * w + b * w1), a * qd + b * qd1)

  def change(self, s, s1):
    """What the network must output to get from s to s1."""
    p, r, v, w, q, qd, _ = split(s)
    p1, r1, v1, w1, q1, qd1, load1 = split(s1)
    inv = _inv(r)
    dp, dr, dq = self._drift(s, v1, w1, qd1)
    return torch.cat([
      rotate(inv, p1 - p) - dp, _log(quat_mul(inv, r1)) - dr, rotate(inv, v1 - v),
      rotate(inv, w1 - w), q1 - q - dq, qd1 - qd, load1], -1)

  def integrate(self, s, c):
    p, r, v, w, q, qd, _ = split(s)
    cp, cr, cv, cw, cq, cqd, load = c.split((3, 3, 3, 3, J, J, 1), -1)
    v1 = (v + rotate(r, cv)).clamp(-40, 40)
    w1 = (w + rotate(r, cw)).clamp(-60, 60)
    qd1 = (qd + cqd).clamp(-60, 60)
    dp, dr, dq = self._drift(s, v1, w1, qd1)
    r1 = quat_mul(r, _exp(cr + dr))
    r1 = r1 / r1.norm(dim=-1, keepdim=True)
    return torch.cat([p + rotate(r, cp + dp), r1, v1, w1, q + cq + dq, qd1, load.clamp(min=0)], -1)

  def forward(self, s, action, dynamics):
    x = self.inputs(self.features(s, action, dynamics))
    with torch.autocast(s.device.type, torch.bfloat16, enabled=s.is_cuda):
      y = self.net(x)
    return self.integrate(s, y.float() * self.outputs.std + self.outputs.mean)

  def error(self, s_hat, s):
    """Prediction error in units of the typical one-step change."""
    p, r, v, w, q, qd, load = split(s)
    ph, rh, vh, wh, qh, qdh, lh = split(s_hat)
    inv = _inv(r)
    e = torch.cat([
      rotate(inv, ph - p), _log(quat_mul(inv, rh)), rotate(inv, vh - v),
      rotate(inv, wh - w), qh - q, qdh - qd, lh - load], -1)
    # Positions move by about velocity change x dt, a better scale than their tiny
    # corrections to the drift.
    std = self.outputs.std
    pos = lambda own, vel: torch.maximum(own, vel * self.dt)  # noqa: E731
    scale = torch.cat([
      pos(std[:3], std[6:9]), pos(std[3:6], std[9:12]), std[6:12],
      pos(std[12:12 + J], std[12 + J:12 + 2 * J]), std[12 + J:]])
    return e / scale


class _Snow(mdp.SnowAction):
  """Rider tracking on imagined states. Everything is inherited; only the entity and the
  buffers are swapped."""

  def __init__(self, real: mdp.SnowAction, env):
    self.__dict__.update(copy.copy(real.__dict__))
    self._snow_graph = None
    self._env, self._entity = env, env.scene["robot"]


class Imagination:
  """Looks like the environment to mdp.py, but holds predicted states."""

  def __init__(self, env):
    self.kinematics = Kinematics(env)
    real = env.scene["robot"]
    self.device, self.step_dt, self.physics_dt = env.device, env.step_dt, env.step_dt
    self.num_envs = 0
    self._defaults = real.data.default_joint_pos[:1], real.data.soft_joint_pos_limits[:1]
    entity = SimpleNamespace(
      data=None, joint_names=real.joint_names, body_names=real.body_names,
      geom_names=real.geom_names)
    self.scene = {"robot": entity}
    self.action_manager = SimpleNamespace(action=None, prev_action=None, get_term=lambda _: self.snow)
    self.snow = _Snow(mdp.snow(env), self)
    self.obs_terms = env.cfg.observations["actor"].terms
    self.rewards = {k: r for k, r in env.cfg.rewards.items() if r.func not in
                    (emdp.is_alive, emdp.is_terminated)}
    weights = {r.func: r.weight for r in env.cfg.rewards.values()}
    self.alive, self.fell = weights[emdp.is_alive], weights[emdp.is_terminated]
    self.body = mdp.BodyInSnow(None, env)
    # Track which obs terms have a history buffer, and their slice in the packed frame.
    dims = env.observation_manager.group_obs_term_dim["actor"]
    lo, hi = [], []
    self._hist_terms = []
    self._hist_slices: dict[str, tuple[int, int]] = {}
    self.hist_len = 0
    offset = 0
    for (k, t), shape in zip(self.obs_terms.items(), dims, strict=True):
      d = int(shape[0])
      a = float(t.noise.n_min) if t.noise is not None else 0.0
      b = float(t.noise.n_max) if t.noise is not None else 0.0
      lo.append(torch.full((d,), a, device=self.device))
      hi.append(torch.full((d,), b, device=self.device))
      if t.history_length > 0:
        if self.hist_len and self.hist_len != t.history_length:
          raise NotImplementedError("mixed history_length across obs terms")
        self.hist_len = t.history_length
        frame_d = d // t.history_length
        self._hist_terms.append((k, t))
        self._hist_slices[k] = (offset, offset + frame_d)
        offset += frame_d
    self.hist_dim = offset
    self.history: torch.Tensor | None = None
    self._noise_lo = torch.cat(lo)
    self._noise_hi = torch.cat(hi)
    self._noise_span = self._noise_hi - self._noise_lo

  def sample_obs_noise(self, steps: int, batch: int) -> torch.Tensor:
    """Pre-sample uniform sensor noise for an entire imagined rollout (steps, batch, obs_dim)."""
    u = torch.rand(steps, batch, len(self._noise_lo), device=self.device)
    return self._noise_lo + u * self._noise_span

  def _eval_term(self, t) -> torch.Tensor:
    if t.func is emdp.builtin_sensor:
      return getattr(self.scene["robot"].data, t.params["sensor_name"].split("/")[1])
    return t.func(self, **t.params)

  def _hist_frame(self) -> torch.Tensor:
    return torch.cat([self._eval_term(t) for _, t in self._hist_terms], -1)

  def set(self, state, rider, action, prev_action=None, history: torch.Tensor | None = None):
    """Start from a stored state. action is the last one applied."""
    self.num_envs = len(state)
    for k, v in rider.items():
      setattr(self.snow, k, v.clone())
    self.snow.progress = torch.zeros(self.num_envs, device=self.device)
    self.snow.just_landed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.action_manager.action = action
    self.action_manager.prev_action = action if prev_action is None else prev_action
    self._show(state)
    if self.hist_len > 0:
      if history is None:
        self.history = self._hist_frame()[:, None].expand(-1, self.hist_len, -1)
      else:
        self.history = history

  def _show(self, state):
    self.state, n = state, self.num_envs
    p, r, v, w, q, qd, load = split(state)
    d = self.kinematics(state)
    d.joint_pos, d.joint_vel = q, qd
    d.default_joint_pos = self._defaults[0].expand(n, -1)
    d.default_joint_vel = torch.zeros_like(q)
    d.soft_joint_pos_limits = self._defaults[1].expand(n, -1, -1)
    # mdp.py only asks for the board's velocity.
    d.body_com_lin_vel_w = v[:, None].expand(-1, self.kinematics.nb, -1)
    self.scene["robot"].data = d
    self.snow.normal_force = load[:, 0] * LOAD_SCALE

  def advance(self, action, model):
    """One control step. model maps (state, action, dynamics) to the next state."""
    s = self.snow
    s.process_actions(action)
    self.action_manager.prev_action, self.action_manager.action = self.action_manager.action, action
    self._show(model(self.state, action, s.dynamics))
    # Below 5% of body weight the model's load is noise.
    contact = torch.where(s.normal_force > 20.0, s.normal_force, 0.0)
    s._track(contact, split(self.state)[3])
    if self.hist_len > 0 and self.history is not None:
      self.history = torch.cat([self.history[:, 1:], self._hist_frame()[:, None]], 1)

  def observe(self, noise: bool = False, obs_noise: torch.Tensor | None = None) -> torch.Tensor:
    out = []
    for k, t in self.obs_terms.items():
      if k in self._hist_slices:
        a, b = self._hist_slices[k]
        x = self.history[:, :, a:b].reshape(self.num_envs, -1)
      else:
        x = self._eval_term(t)
      out.append(x)
    obs = torch.cat(out, -1)
    if obs_noise is not None:
      return obs + obs_noise
    if noise:
      u = torch.rand_like(obs)
      return obs + self._noise_lo + u * self._noise_span
    return obs

  def privileged(self) -> torch.Tensor:
    """Extra critic inputs: bookkeeping that rewards depend on but the policy cannot see."""
    s = self.snow
    return torch.cat([
      mdp.board_state(self), mdp.terrain_preview(self), mdp.rider_command(self),
      mdp.grab_state(self), s.phase[:, None], s.trick, s.rotation.clamp(-3, 3), s.landed_error[:, None].clamp(max=2.0),
      s.landed_align[:, None], s.grab_time[:, None], s.grab_ok[:, None].float(),
      s.since_landing[:, None].clamp(max=2.0), s.ground_time[:, None].clamp(max=0.2), s.dynamics], -1)

  def termination(self, width: float = 0.03) -> torch.Tensor:
    """1 if the rider is down or out of the lane, else 0, with a smooth gradient."""
    margin = torch.minimum(self.body.margin(self), mdp.lane_margin(self))
    soft = torch.sigmoid(-margin / width)
    return (margin < 0).float() + soft - soft.detach()

  def reward_terms(self) -> dict[str, torch.Tensor]:
    return {k: r.weight * self.step_dt * r.func(self, **r.params) for k, r in self.rewards.items()}

  def reward(self, done: torch.Tensor) -> torch.Tensor:
    return sum(self.reward_terms().values()) + self.step_dt * (
      self.alive * (1 - done) + self.fell * done)
