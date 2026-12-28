"""Render the reference clips. The motion is posed frame by frame: no policy, no physics.

uv run python scripts/preview_reference.py --trick indy fs_cork_720
"""

import argparse
import math
from pathlib import Path

import mediapy
import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_mul

from g1_snowboard.mdp import _axis_quat, snow, trick_quat
from g1_snowboard.reference import CLIPS, VARIANTS
from g1_snowboard.snow import rotate
from g1_snowboard.tricks import TRICKS


class Player:
  """Poses the rider along a jump, without physics. Lane 6 is the big air jump."""

  def __init__(self, width: int = 1280, height: int = 720, lane: int = 6):
    cfg = load_env_cfg("Snowboard-Spin-G1", play=True)
    cfg.viewer.distance = 4.2
    cfg.viewer.width, cfg.viewer.height = width, height
    self.env = ManagerBasedRlEnv(cfg, device="cpu", render_mode="rgb_array")
    self.env.reset()
    self.snow, self.lane, self.speed = snow(self.env), torch.tensor([lane]), 7.5 if lane < 6 else 8.0
    c = self.snow.cfg.park
    self.z_lip, self.climb, self.flight = (
      float(v) for v in self.snow.park.flight(torch.tensor([self.speed]), self.lane))
    self.start = -self.snow.cfg.approach_length / self.speed
    self.end = self.flight + self.snow.cfg.recovery_time

  def pose(self, name: str, t: float, variant: int = 0) -> None:
    """Show trick `name` at t seconds after takeoff."""
    t = float(t)
    s, robot, item = self.snow, self.env.scene["robot"], TRICKS[name]
    trick = torch.tensor([[item.spin, item.flip]])
    clip = torch.tensor([CLIPS.index(item.clip) * VARIANTS + variant])
    x, y = torch.tensor([s.cfg.park.lip_x + self.speed * t]), s.park.lane_y(self.lane)
    frac = min(max(t / self.flight, 0.0), 1.0)
    if t < 0:
      phase, (z, slope, _) = 1 - t / self.start, s.park.height_grad(x, y)
      pitch = -torch.atan(slope)
    else:
      phase = 1 + frac if t < self.flight else 2 + (t - self.flight) / s.cfg.recovery_time
      ground, slope = s.park.base(x, self.lane)
      z = torch.maximum(ground, torch.tensor(self.z_lip + self.climb * t - 4.905 * t * t))
      # Turn from the take-off angle to the landing's.
      lip, land = math.atan(-self.climb / self.speed), -torch.atan(
        s.park.base(torch.clamp(x, min=s.cfg.park.lip_x + self.speed * self.flight), self.lane)[1])
      pitch = lip + frac * (land - lip)
    get = lambda table: s.reference.sample(table, clip, torch.tensor([phase]))  # noqa: E731
    q_slope = _axis_quat(pitch, (0.0, 1.0, 0.0))
    rel = get(s.reference.pelvis_quat)
    quat = quat_mul(quat_mul(q_slope, trick_quat(frac * trick)), rel / rel.norm())
    pos = torch.stack([x, y, z], -1) + rotate(q_slope, get(s.reference.pelvis_pos))
    robot.write_root_link_pose_to_sim(torch.cat([pos, quat], -1))
    joints = get(s.reference.joint_pos)
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    self.env.sim.forward()


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--trick", nargs="+", choices=[*TRICKS, "all"], default=["straight"])
  p.add_argument("--variant", type=int, default=0)
  p.add_argument("--slowdown", type=float, default=2.0)
  p.add_argument("--out-dir", type=Path, default=Path("media/tricks"))
  a = p.parse_args()
  player = Player()
  a.out_dir.mkdir(parents=True, exist_ok=True)
  for name in TRICKS if "all" in a.trick else a.trick:
    frames = []
    for i in range(int((player.end - player.start) * 50 * a.slowdown)):
      player.pose(name, player.start + i / 50 / a.slowdown, a.variant)
      frames.append(player.env.render())
    mediapy.write_video(a.out_dir / f"{name}.mp4", frames, fps=50)
    print("wrote", a.out_dir / f"{name}.mp4", len(frames), "frames", flush=True)


if __name__ == "__main__":
  main()
