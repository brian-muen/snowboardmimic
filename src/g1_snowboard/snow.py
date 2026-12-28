"""Snow contact model for a snowboard.

The board base is sampled at three rows of points (toe edge, centre, heel edge). Each
point below the surface gets a spring-damper normal force and direction-dependent
friction. Along the local edge the board glides. Across it, grip ramps from near zero
when the board is flat to a hard edge hold when it is tilted. Edge directions follow
the sidecut, so a tilted board turns by itself: carving is emergent.

Friction is viscous below the Coulomb limit. The total viscous gain is
set by tangential_damping. The cost is slow creep
when an edge should hold statically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .park import Park


@dataclass(frozen=True)
class BoardCfg:
  length: float = 1.2
  waist_width: float = 0.23
  thickness: float = 0.02
  sidecut_radius: float = 5.0
  mass: float = 3.5
  """Includes bindings."""
  inertia: tuple[float, float, float] = (0.03, 0.45, 0.47)
  """About the long, lateral and vertical board axes."""
  stance_width: float = 0.38
  duck_deg: float = 10.0
  """Each foot is turned outward by this much."""

  def half_width(self, s):
    return self.waist_width / 2 + s * s / (2 * self.sidecut_radius)

  def profile(self):
    """Mesh stations and the rounded base outline, in metres."""
    x = np.linspace(-self.length / 2, self.length / 2, 41)
    over = np.clip((np.abs(x) - (self.length / 2 - 0.14)) / 0.14, 0, 1)
    width = np.maximum(self.half_width(x) * np.sqrt(1 - over**2), 0.004)
    return x, width, self.rocker(x)

  def rocker(self, s):
    """Upturn of nose and tail above the flat base."""
    return 2.5 * (abs(s) - 0.4 * self.length).clip(min=0.0) ** 2


@dataclass(frozen=True)
class SnowCfg:
  hardness: float = 4e7
  """Low end of measured slope resistance (N/m³). See PHYSICS.md."""
  engagement_depth: float = 0.3
  """Regularize the effective compressed volume for explicit integration (m)."""
  damping: float = 5000.0
  """Normal damping per unit area (Pa s/m)."""
  max_pressure: float = 900000.0
  mu_glide: float = 0.04
  mu_flat: float = 0.08
  """Sideways friction of a flat board."""
  mu_edge: float = 1.1
  """Upper bound on effective cross-board friction for steep edge angles."""
  edge_start_deg: float = 2.0
  edge_full_deg: float = 20.0
  tangential_damping: float = 750.0
  """Cap on total viscous friction gain (N s/m)."""
  shear_strength: float = 40000.0
  """Lateral failure stress of groomed snow against a buried leading edge (Pa).

  Low end of the 40 to 400 kPa measured by Mössner et al. See PHYSICS.md."""
  sidewall_damping: float = 375.0
  """Cap on the viscous gain of the buried leading edge (N s/m)."""
  snow_density: float = 0.0
  """Experimental sidewall displacement density (kg/m³). Zero disables it."""
  drag: float = 0.2
  """0.5 * rho * Cd * A of the rider (N s^2/m^2). The G1's links have a mean
  projected area of about 0.31 m². With Cd = 1 and 1.3 kg/m³ this gives 0.2."""
  points_per_row: int = 9


def rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """Rotate v (..., 3) by unit quaternion q (..., 4; wxyz)."""
  w, u = q[..., :1], q[..., 1:]
  t = 2 * torch.cross(u.expand_as(v), v, dim=-1)
  return v + w * t + torch.cross(u.expand_as(v), t, dim=-1)


class SnowModel:
  def __init__(self, board: BoardCfg, snow: SnowCfg, park: Park, device: str = "cpu"):
    self.cfg, self.park = snow, park
    x, width, z = board.profile()
    if not 3 <= snow.points_per_row <= len(x):
      raise ValueError("Expected 3 to 41 stations")
    idx = np.linspace(0, len(x) - 1, snow.points_per_row).round().astype(int)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    self.radius = float(np.sqrt(x*x + width*width + z*z).max())
    self.outline = tensor(np.concatenate([
      np.stack([x, sign * width, z], axis=1) for sign in (-1, 1)
    ]))
    s, hw, up = (tensor(a[idx]) for a in (x, width, z))
    # Integrate the full mesh strip areas, assigning each strip to its nearest
    # station (split ties). Three equal strips span the board across its width.
    centres = (x[1:] + x[:-1]) / 2
    nearest = np.abs(centres[:, None] - x[idx])
    weights = np.isclose(nearest, nearest.min(axis=1, keepdims=True))
    areas = np.diff(x) * (width[1:] + width[:-1])
    self.area = tensor((areas / weights.sum(1)) @ weights / 3).repeat(3)
    # Signed tributary lengths along the board. Only the two outer rows
    # displace snow, and only on the side advancing into it.
    lengths = tensor((np.diff(x) / weights.sum(1)) @ weights)
    self.side_length = torch.cat([-lengths, torch.zeros_like(lengths), lengths])
    self.thickness = board.thickness
    zero, one = torch.zeros_like(s), torch.ones_like(s)
    slope = s / board.sidecut_radius
    # Board frame: x to the nose, y to the heel side, z up; origin on the base.
    self.board_x = torch.tensor([[1., 0., 0.]], device=device)
    self.board_y = torch.tensor([0., 1., 0.], device=device)
    self.points = torch.cat(
      [torch.stack([s, side * hw, up], -1) for side in (-1.0, 0.0, 1.0)]
    )
    tangents = torch.cat(
      [torch.stack([one, side * slope, zero], -1) for side in (-1.0, 0.0, 1.0)]
    )
    self.tangents = tangents / tangents.norm(dim=-1, keepdim=True)

  def __call__(self, pos, quat, com, lin_vel_com, ang_vel, dynamics=None):
    """Snow wrench on the board.

    Args are world-frame tensors of shape (N, 3) (quat: (N, 4)). Returns the force, the
    torque about ``com``, and the total normal force.
    """
    c = self.cfg
    q = quat.unsqueeze(1)
    p = pos.unsqueeze(1) + rotate(q, self.points.expand(len(pos), -1, -1))
    r = p - com.unsqueeze(1)
    v = lin_vel_com.unsqueeze(1) + torch.cross(ang_vel.unsqueeze(1).expand_as(r), r, -1)
    h, n = self.park.surface(p[..., 0], p[..., 1])
    depth = (h - p[..., 2]) * n[..., 2]
    vn = (v * n).sum(-1)
    d = depth.clamp_min(0.0)
    pressure = c.hardness * d.square() / (d + c.engagement_depth) - c.damping * vn
    fn = self.area * pressure.clamp(0.0, c.max_pressure)
    fn = torch.where(depth > 0, fn, 0.0)
    total = fn.sum(-1, keepdim=True)

    board_y = self.board_y.to(self.points).expand_as(self.points)
    sin_tilt = (rotate(q, board_y.expand(len(pos), -1, -1)) * n).sum(-1).abs()
    lo = math.sin(math.radians(c.edge_start_deg))
    hi = math.sin(math.radians(c.edge_full_deg))
    engage = ((sin_tilt - lo) / (hi - lo)).clamp(0.0, 1.0)

    load_fraction = fn / total.clamp_min(1e-6)

    def friction(speed, mu):
      # Use one friction budget per direction over the loaded patch. The
      # pressure-weighted RMS includes both sliding and rotation. Clipping
      # each point independently loses spin resistance in a saturated skid.
      rms = (load_fraction * speed.square()).sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
      gain = (mu * total / rms).clamp_max(c.tangential_damping)
      return -load_fraction * gain * speed

    glide = c.mu_glide
    grip = 1.0
    if dynamics is not None:
      glide = glide * (1 + dynamics[:, :1])
      grip = 1 + dynamics[:, 1:2]

    def traction(directions, mu):
      t = rotate(q, directions.expand(len(pos), -1, -1))
      t = t - (t * n).sum(-1, keepdim=True) * n
      t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      lat = torch.cross(n, t, dim=-1)
      ft = friction((v * t).sum(-1), glide)
      fl = friction((v * lat).sum(-1), mu * grip)
      return ft.unsqueeze(-1) * t + fl.unsqueeze(-1) * lat, lat

    # A flat base slides along the board axis. Only the engaged fraction
    # follows the curved edge. Blend after limiting so a small edge angle
    # cannot saturate the entire contact patch with sidecut steering.
    base, lateral = traction(self.board_x.to(self.points), c.mu_flat)
    # A skidding edge cuts snow. Its lateral reaction scales as N tan(tilt).
    # Base sliding already contributes mu_flat. Limit the extra cutting
    # contribution *after* accounting for the base/edge blend below.
    cos_tilt = (1.0 - sin_tilt.square()).clamp_min(1e-6).sqrt()
    cutting = sin_tilt / cos_tilt
    edge_mu = (c.mu_flat + cutting / engage.clamp_min(1e-6)).clamp_max(c.mu_edge)
    edge, _ = traction(self.tangents, edge_mu)
    f = fn.unsqueeze(-1) * n + torch.lerp(base, edge, engage.unsqueeze(-1))
    if c.shear_strength > 0 or c.snow_density > 0:
      # The side advancing into the snow must shear it over the buried depth
      # and length. A lifted leading edge slides free. A buried one catches.
      # Local velocity includes spin, so nose and tail may push opposite sides.
      slip = (v * lateral).sum(-1)
      length = self.side_length.to(slip)
      outward = (slip * length.sign()).clamp_min(0.0)
      wall = length.abs() * d.clamp_max(self.thickness)
      shear = c.shear_strength * grip * wall
      cap = c.sidewall_damping * length.abs() / length.clamp_min(0.0).sum()
      push = torch.minimum(shear, cap * outward) + c.snow_density * wall * outward.square()
      f = f - (push * length.sign()).unsqueeze(-1) * lateral
    return f.sum(1), torch.cross(r, f, dim=-1).sum(1), total.squeeze(-1)
