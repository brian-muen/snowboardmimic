"""Render a rollout to MP4. Without a checkpoint the robot just holds its stance.

uv run python scripts/rollout.py --task Snowboard-Jump-G1 --lane 2 --out jump.mp4
"""

import argparse
from dataclasses import asdict

import mediapy
import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from g1_snowboard.mdp import snow
from g1_snowboard.tricks import TRICKS
from g1_snowboard.wm_trainer import Policy


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--task", default="Snowboard-Ride-G1")
  p.add_argument("--checkpoint")
  p.add_argument("--lane", type=int)
  p.add_argument("--trick", help="force a specific trick name (e.g. bs_720)")
  p.add_argument("--start-x", type=float, help="start here instead of at the top")
  p.add_argument("--start-speed", type=float, default=7.0, help="used with --start-x")
  p.add_argument("--seconds", type=float, default=8.0)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  p.add_argument("--out", default="rollout.mp4")
  a = p.parse_args()

  cfg = load_env_cfg(a.task, play=True)
  cfg.scene.num_envs, cfg.seed = 1, a.seed
  cfg.viewer.width, cfg.viewer.height = 1280, 720
  if a.lane is not None:
    cfg.events["reset_rider"].params["lanes"] = (a.lane, a.lane)
  if a.trick is not None:
    cfg.events["reset_rider"].params["tricks"] = (a.trick,)
  if a.start_x is not None:
    cfg.events["reset_rider"].params |= {
      "x_range": (a.start_x, a.start_x + 0.01), "speed_range": (a.start_speed, a.start_speed + 0.01)
    }
  env = ManagerBasedRlEnv(cfg, device=a.device, render_mode="rgb_array")
  wrapped = RslRlVecEnvWrapper(env)
  if a.checkpoint and "policy" in torch.load(a.checkpoint, map_location="cpu", weights_only=False):
    # From train_wm.py.
    actor = Policy.load(a.checkpoint, a.device)
    policy = lambda obs: actor(obs["actor"])  # noqa: E731
  elif a.checkpoint:
    runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(a.task)), device=a.device)
    runner.load(a.checkpoint, load_cfg={"actor": True}, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)
  else:
    policy = lambda obs: torch.zeros(1, env.action_manager.total_action_dim, device=a.device)  # noqa: E731

  obs, _ = wrapped.reset()
  frames, s = [], snow(env)
  pool = env.event_manager.get_term_cfg("reset_rider").params.get("tricks", ("straight",))
  trick_name = pool[int(s.trick_idx[0])] if len(pool) else "straight"
  spec = TRICKS.get(trick_name)
  print(f"trick={trick_name} spec={spec}", flush=True)
  for i in range(int(a.seconds / env.step_dt)):
    with torch.inference_mode():
      obs, _, done, _ = wrapped.step(policy(obs))
    frames.append(env.render())
    if i % 25 == 0:
      print(f"t={i * env.step_dt:4.1f} x={s.board_pos[0, 0]:5.1f} vx={s.board_vel[0, 0]:4.1f} "
            f"air={s.air_time[0]:.2f} N={s.normal_force[0]:4.0f} spin={s.rotation[0, 0]:+.2f}")
    if done.any():
      why = [n for n in env.termination_manager.active_terms if env.termination_manager.get_term(n)[0]]
      print(f"episode ended at {i * env.step_dt:.2f}s: {why}")
      break
  mediapy.write_video(a.out, frames, fps=round(1 / env.step_dt))
  print("wrote", a.out)


if __name__ == "__main__":
  main()
