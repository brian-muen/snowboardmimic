"""Sequence shots: one picture showing the rider several times along a jump.

uv run python scripts/render_sequences.py --trick fs_cork_720 --out-dir media/sequences
"""

import argparse
import copy
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image
from preview_reference import Player

from g1_snowboard.tricks import TRICKS


class Photographer:
  """A still camera beside the biggest kicker."""

  def __init__(self, width: int, height: int, lane: int = 5):
    self.player = Player(lane=lane)
    # Render from a private copy, so the scene can be tidied up for the picture.
    self.model = m = copy.copy(self.player.env.sim.mj_model)
    m.vis.global_.offwidth, m.vis.global_.offheight = width, height
    m.vis.quality.shadowsize = 8192
    c, park = self.player.snow.cfg.park, self.player.snow.park
    # Leave only this kicker standing.
    ny, nx = m.hfield_nrow[0], m.hfield_ncol[0]
    xs = torch.linspace(c.x_min, c.x_max, nx)
    y = float(park.lane_y(self.player.lane))
    ys = np.linspace(-m.hfield_size[0][1], m.hfield_size[0][1], ny)
    data, z0 = m.hfield_data.reshape(ny, nx), m.geom("park").pos[2]
    plain = (park.base(xs, self.player.lane.expand(nx))[0].numpy() - z0) / m.hfield_size[0][2]
    data[np.abs(ys - y) > c.lane_width / 2] = np.clip(plain, 0, 1)
    for i in range(1, park.cfg.num_lanes):
      m.geom(f"lip_{i}").rgba[3] = float(i == lane)
    self.data, self.renderer = mujoco.MjData(m), mujoco.Renderer(m, height, width)
    self.robot = [i for i in range(m.ngeom) if m.geom_bodyid[i] > 0]
    self.y, self.c = y, c

  def camera(self, x, z, distance, azimuth, elevation, fovy):
    self.model.vis.global_.fovy = fovy
    self.cam = mujoco.MjvCamera()
    self.cam.lookat[:] = x, self.y, z
    self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation

  def shoot(self, name, t):
    """Picture and rider mask. t is None for the empty slope."""
    r = self.renderer
    if t is not None:
      self.player.pose(name, t)
      self.data.qpos[:] = self.player.env.sim.data.qpos[0].cpu().numpy()
    else:
      self.data.qpos[2] = 500.0
    mujoco.mj_forward(self.model, self.data)
    r.update_scene(self.data, self.cam)
    image = r.render().astype(np.float32)
    r.enable_segmentation_rendering()
    r.update_scene(self.data, self.cam)
    ids = r.render()
    r.disable_segmentation_rendering()
    mask = np.isin(ids[..., 0], self.robot) & (ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
    return image, mask

  def sequence(self, name, times, size):
    """All poses in one picture. Rendered large, so shrinking smooths the edges."""
    empty, _ = self.shoot(name, None)
    out, shade = empty.copy(), np.ones_like(empty)
    shots = [self.shoot(name, t) for t in times]
    for image, mask in shots:
      shadow = np.clip(image / np.maximum(empty, 1), 0, 1)
      shade = np.minimum(shade, np.where(mask[..., None], 1.0, shadow))
    out *= shade
    for image, mask in shots:
      out[mask] = image[mask]
    return Image.fromarray(out.astype(np.uint8)).resize(size, Image.LANCZOS)

  def strip(self, name, fractions, size, step=0.21, arc=0.07):
    """The airborne poses side by side on a transparent background, following a
    shallow arc. The real jump drops too far to fit a small picture."""
    out = None
    for i, f in enumerate(fractions):
      t = f * self.player.flight
      self.player.pose(name, t)
      root = self.player.env.scene["robot"].data.root_link_pos_w[0]
      self.camera(float(root[0]), float(root[2]) - 0.25, 7.5, 90, 4, 21)
      image, mask = self.shoot(name, t)
      h, w = mask.shape
      if out is None:
        out = np.zeros((h, w, 4), np.float32)
      u = i - (len(fractions) - 1) / 2
      move = int(u * step * w), int(arc * h * (u * u - 1.5))
      image, mask = (np.roll(x, move[::-1], (0, 1)) for x in (image, mask))
      out[mask] = np.dstack([image, np.full((h, w), 255)])[mask]
    # Transparent pixels are black already, so shrinking gives premultiplied colour.
    small = np.array(Image.fromarray(out.astype(np.uint8)).resize(size, Image.BOX), np.float32)
    small[..., :3] = np.clip(small[..., :3] * 255 / np.maximum(small[..., 3:], 1), 0, 255)
    return Image.fromarray(small.astype(np.uint8))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--trick", nargs="+", choices=[*TRICKS, "all"], default=["all"])
  p.add_argument("--hero", choices=list(TRICKS), help="also render one wide shot on the slope")
  p.add_argument("--big-air", action="store_true", help="put the hero shot on the big air jump")
  p.add_argument("--out-dir", type=Path, default=Path("media/sequences"))
  a = p.parse_args()
  a.out_dir.mkdir(parents=True, exist_ok=True)
  if a.hero:
    ph = Photographer(5120, 2880, lane=6 if a.big_air else 5)
    if a.big_air:
      ph.camera(x=20.0, z=-3.9, distance=19, azimuth=70, elevation=-9, fovy=38)
    else:
      ph.camera(x=17.9, z=-2.0, distance=15, azimuth=78, elevation=1, fovy=36)
    f = ph.player.flight
    times = [-0.36, *np.linspace(0.04, 0.97, 9 if a.big_air else 7) * f]
    ph.sequence(a.hero, times, (2560, 1440)).save(a.out_dir / "hero.png")
    print("wrote hero", flush=True)
    return
  ph = Photographer(3200, 1200)
  for name in TRICKS if "all" in a.trick else a.trick:
    ph.strip(name, (0.08, 0.3, 0.5, 0.7, 0.93), (960, 360)).save(a.out_dir / f"{name}.webp", quality=90)
    print("wrote", name, flush=True)


if __name__ == "__main__":
  main()
