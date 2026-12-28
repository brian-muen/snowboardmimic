"""Terrain park: an analytic snow surface, plus a matching heightfield for rendering.

World frame: +x is downhill, +y is across the slope, +z is up. The park is split into
lanes along y. Lane 0 is a plain slope; later lanes have progressively bigger kickers.
The physics queries the analytic surface, so slopes and normals are exact and lookups
are cheap on the GPU. The heightfield is visual only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch


@dataclass(frozen=True)
class ParkCfg:
  slope_deg: float = 18.0
  runout_start: float = 45.0
  """x where the slope starts flattening out."""
  runout_blend: float = 12.0
  lip_x: float = 14.0
  kicker_heights: tuple[float, ...] = (0.0, 0.2, 0.4, 0.65, 0.95, 1.3, 1.2)
  """Lip height above the slope, one per lane (m)."""
  kicker_lengths: tuple[float, ...] = (3.0, 3.0, 3.5, 4.0, 4.5, 5.0, 4.6)
  steep_landings: tuple[tuple[int, float], ...] = ((6, 35.0),)
  """(lane, slope below its lip in degrees); other lanes keep the plain slope. A steep landing gives more air for the same impact, because
  the rider meets the snow at a shallower angle."""
  landing_blend: float = 2.0
  """Distance over which the slope steepens after the lip (m)."""
  landing_length: float = 16.0
  """Where the steep part starts to flatten out, measured from the lip (m)."""
  landing_exit: float = 14.0
  """Distance over which it returns to the normal slope (m). Shorter is a harder squash."""
  kicker_half_width: float = 2.5
  lane_width: float = 7.0
  wall: float = 0.25
  """Horizontal distance over which a kicker's back and side walls drop to the slope."""
  x_min: float = -5.0
  x_max: float = 75.0

  def __post_init__(self) -> None:
    if len(self.kicker_heights) != len(self.kicker_lengths):
      raise ValueError("kicker_heights and kicker_lengths must have equal length")

  @property
  def num_lanes(self) -> int:
    return len(self.kicker_heights)


class Park:
  def __init__(self, cfg: ParkCfg, device: str = "cpu"):
    self.cfg = cfg
    self._H = torch.tensor(cfg.kicker_heights, device=device, dtype=torch.float)
    self._L = torch.tensor(cfg.kicker_lengths, device=device, dtype=torch.float)
    self._tan = math.tan(math.radians(cfg.slope_deg))
    # How much steeper each landing is than the slope.
    self._steeper = torch.zeros(cfg.num_lanes, device=device)
    for lane, degrees in cfg.steep_landings:
      if lane < cfg.num_lanes:
        self._steeper[lane] = math.tan(math.radians(degrees)) - self._tan

  def lane_y(self, lane: torch.Tensor) -> torch.Tensor:
    return (lane.float() - (self.cfg.num_lanes - 1) / 2) * self.cfg.lane_width

  def lane_of(self, y: torch.Tensor) -> torch.Tensor:
    idx = torch.round(y / self.cfg.lane_width + (self.cfg.num_lanes - 1) / 2)
    return torch.nan_to_num(idx).long().clamp(0, self.cfg.num_lanes - 1)

  @staticmethod
  def _ease(x: torch.Tensor, start: float, width: float):
    """A ramp from 0 to 1 over width, and its integral."""
    v = (x - start).clamp(0.0, width)
    return v / width, v * v / (2 * width) + (x - start - width).clamp(min=0.0)

  def base(
    self, x: torch.Tensor, lane: torch.Tensor | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Height and dh/dx of the snow without kickers.

    With a lane (same shape as x, or broadcastable) this includes its landing; without
    one it is the plain slope.
    """
    c = self.cfg
    u = (x - c.runout_start).clamp(0.0, c.runout_blend)
    beyond = (x - c.runout_start - c.runout_blend).clamp(min=0.0)
    h = -self._tan * (x - u * u / (2 * c.runout_blend) - beyond)
    hx = -self._tan * (1 - u / c.runout_blend)
    if lane is not None:
      on, on_sum = self._ease(x, c.lip_x, c.landing_blend)
      off, off_sum = self._ease(x, c.lip_x + c.landing_length, c.landing_exit)
      h = h - self._steeper[lane] * (on_sum - off_sum)
      hx = hx - self._steeper[lane] * (on - off)
    return h, hx

  def flight(self, vx: torch.Tensor, lane: torch.Tensor):
    """Ballistic flight of the board off a lane's lip at horizontal speed vx.

    Returns the lip height, the take-off climb rate and the air time.
    """
    c = self.cfg
    lip = torch.full_like(vx, c.lip_x)
    z0 = self.base(lip)[0] + self._H[lane]
    vz = vx * (2 * self._H[lane] / self._L[lane] - self._tan)
    lo, hi = torch.zeros_like(vx), torch.full_like(vx, 4.0)
    for _ in range(24):
      t = (lo + hi) / 2
      above = z0 + vz * t - 4.905 * t * t > self.base(c.lip_x + vx * t, lane)[0]
      lo, hi = torch.where(above, t, lo), torch.where(above, hi, t)
    return z0, vz, (lo + hi) / 2

  def height_grad(
    self, x: torch.Tensor, y: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Surface height, dh/dx and dh/dy."""
    c = self.cfg
    lane = self.lane_of(y)
    h, hx = self.base(x, lane)
    H, L = self._H[lane], self._L[lane]
    u = x - (c.lip_x - L)
    ramp = (u >= 0) & (u <= L)
    back = (u > L) & (u < L + c.wall)
    b = torch.where(ramp, H * (u / L) ** 2, 0.0)
    b = torch.where(back, H * (1 - (u - L) / c.wall), b)
    bx = torch.where(ramp, 2 * H * u / L**2, 0.0)
    bx = torch.where(back, -H / c.wall, bx)
    dy = y - self.lane_y(lane)
    side = (dy.abs() - c.kicker_half_width) / c.wall
    w = (1 - side).clamp(0.0, 1.0)
    wy = torch.where((side > 0) & (side < 1), -torch.sign(dy) / c.wall, 0.0)
    return h + w * b, hx + w * bx, wy * b

  def height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return self.height_grad(x, y)[0]

  def surface(
    self, x: torch.Tensor, y: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Surface height and unit normal."""
    h, hx, hy = self.height_grad(x, y)
    n = torch.stack([-hx, -hy, torch.ones_like(hx)], dim=-1)
    return h, n / n.norm(dim=-1, keepdim=True)

  def base_normal(self, x: torch.Tensor, lane: torch.Tensor | None = None) -> torch.Tensor:
    """Unit normal of the slope or landing, ignoring kickers."""
    _, hx = self.base(x, lane)
    n = torch.stack([-hx, torch.zeros_like(hx), torch.ones_like(hx)], dim=-1)
    return n / n.norm(dim=-1, keepdim=True)


def _groomed_snow(size: int = 1024, seed: int = 0) -> np.ndarray:
  """Tileable RGB snow: corduroy running downhill, with soft uneven patches."""
  rng = np.random.default_rng(seed)
  y, x = np.mgrid[0:size, 0:size] / size
  # Smooth noise from a few low, whole-number frequencies, so that it tiles.
  patches = np.zeros((size, size))
  for _ in range(60):
    fx, fy = rng.integers(-14, 15, 2)
    patches += np.cos(2 * np.pi * (fx * x + fy * y) + rng.uniform(0, 7)) / (1 + 0.12 * np.hypot(fx, fy))
  patches /= np.abs(patches).max()
  ridge = 0.5 + 0.5 * np.cos(2 * np.pi * 64 * y)
  shade = 0.93 + 0.035 * ridge + 0.035 * patches + rng.normal(0, 0.008, (size, size))
  tint = np.array([0.965, 0.985, 1.0])
  return (255 * np.clip(shade[..., None] * tint, 0, 1)).astype(np.uint8)


def add_park_visuals(spec: mujoco.MjSpec, cfg: ParkCfg, resolution: float = 0.125):
  """Add the (non-colliding) snow heightfield and lip markers to a scene spec."""
  park = Park(cfg)
  half_y = cfg.num_lanes * cfg.lane_width / 2
  nx = int((cfg.x_max - cfg.x_min) / resolution) + 1
  ny = int(2 * half_y / resolution) + 1
  xs = torch.linspace(cfg.x_min, cfg.x_max, nx)
  ys = torch.linspace(-half_y, half_y, ny)
  gy, gx = torch.meshgrid(ys, xs, indexing="ij")
  z = park.height(gx, gy).numpy().astype(np.float64)
  z0, z1 = float(z.min()), float(z.max())
  snow = _groomed_snow()
  spec.add_texture(
    name="snow", type=mujoco.mjtTexture.mjTEXTURE_2D, width=snow.shape[1],
    height=snow.shape[0], nchannel=3, data=snow.ravel().tolist(),
  )
  # One texture tile covers 8 m.
  mat = spec.add_material(
    name="snow", texrepeat=[(cfg.x_max - cfg.x_min) / 8, 2 * half_y / 8],
    specular=0.0, shininess=0.0)
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "snow"
  spec.add_hfield(
    name="park", nrow=ny, ncol=nx,
    size=[(cfg.x_max - cfg.x_min) / 2, half_y, z1 - z0, 0.5],
    userdata=((z - z0) / (z1 - z0)).ravel().tolist(),
  )
  spec.add_texture(
    name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=[0.20, 0.45, 0.78], rgb2=[0.80, 0.90, 0.98], width=256, height=1536,
  )
  # The robot's own spotlight burns out the snow below it. Turn it into a sun that
  # follows the rider, which also keeps the shadow map sharp around them.
  sun = dict(dir=[0.62, 0.42, -1], diffuse=[0.74, 0.70, 0.64], specular=[0.15] * 3)
  for light in spec.lights:
    light.type, light.castshadow = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, True
    light.pos, light.dir = [-6.2, -4.2, 10], sun["dir"]
    light.diffuse, light.specular = sun["diffuse"], sun["specular"]
  spec.visual.headlight.ambient = [0.44, 0.47, 0.54]
  spec.visual.headlight.diffuse = [0.1, 0.1, 0.1]
  spec.visual.headlight.specular = [0, 0, 0]
  world = spec.worldbody
  if not spec.lights:
    world.add_light(name="park_sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 30], **sun)
  world.add_geom(
    name="park", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="park", material="snow",
    pos=[(cfg.x_max + cfg.x_min) / 2, 0, z0], contype=0, conaffinity=0,
  )
  for lane, height in enumerate(cfg.kicker_heights):
    if height <= 0:
      continue
    x = torch.tensor(cfg.lip_x)
    y = park.lane_y(torch.tensor(lane))
    world.add_geom(
      name=f"lip_{lane}", type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[0.05, cfg.kicker_half_width, 0.01],
      pos=[cfg.lip_x - 0.05, float(y), float(park.height(x, y))],
      rgba=[0.05, 0.32, 0.75, 1], contype=0, conaffinity=0,
    )
  for lane, _ in cfg.steep_landings:
    if lane < cfg.num_lanes:
      _add_big_air(world, park, lane)


def _add_big_air(world, park: Park, lane: int) -> None:
  """Venue dressing for the big air lane. Nothing here collides."""
  c, y0 = park.cfg, float(park.lane_y(torch.tensor(lane)))
  navy, orange, white = [0.03, 0.12, 0.30, 1], [0.95, 0.34, 0.06, 1], [0.97, 0.98, 1.0, 1]
  ground = lambda x: float(park.base(torch.tensor(float(x)), torch.tensor(lane))[0])  # noqa: E731
  tilt = lambda x: -math.atan(float(park.base(torch.tensor(float(x)), torch.tensor(lane))[1]))  # noqa: E731

  def add(name, size, pos, color, angle=0.0, kind=mujoco.mjtGeom.mjGEOM_BOX):
    world.add_geom(
      name=f"big_air_{name}", type=kind, size=size, pos=pos, rgba=color,
      quat=[math.cos(angle / 2), 0, math.sin(angle / 2), 0], contype=0, conaffinity=0)

  # Dyed lines across the landing, every 2.5 m from the lip.
  for i in range(1, 9):
    x = c.lip_x + 2.5 * i
    long = i % 2 == 0
    add(f"line_{i}", [0.07 if long else 0.035, c.kicker_half_width, 0.004],
        [x, y0, ground(x) + 0.004], [0.10, 0.38, 0.85, 1], tilt(x))
  # Flags down both sides of the run.
  side = c.lane_width / 2 - 0.15
  for i, x in enumerate(np.arange(1.0, 50.0, 3.5)):
    for k, s in enumerate((-1, 1)):
      z, y = ground(x), y0 + s * side
      add(f"pole_{i}_{k}", [0.018, 0.6, 0], [x, y, z + 0.6], white, 0, mujoco.mjtGeom.mjGEOM_CYLINDER)
      add(f"flag_{i}_{k}", [0.17, 0.008, 0.28], [x + 0.18, y, z + 0.88], (navy, orange)[i % 2])
  # Banner boards beside the kicker.
  for i in range(3):
    x = c.lip_x - 0.75 - 1.4 * i
    for k, s in enumerate((-1, 1)):
      add(f"board_{i}_{k}", [0.66, 0.02, 0.17],
          [x, y0 + s * (c.kicker_half_width + 0.45), ground(x) + 0.22], (navy, orange, navy)[i], tilt(x))
  # Finish arch.
  x = 56.0
  for k, s in enumerate((-1, 1)):
    add(f"arch_{k}", [0.16, 0.16, 1.7], [x, y0 + s * (side - 0.2), ground(x) + 1.7], navy)
  add("arch_top", [0.17, side - 0.04, 0.32], [x, y0, ground(x) + 3.6], navy)
  add("arch_line", [0.175, side - 0.04, 0.05], [x, y0, ground(x) + 3.35], orange)
