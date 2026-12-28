"""Evaluate one full approach per environment with the training success rules."""

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from g1_snowboard.mdp import snow
from g1_snowboard.reference import VARIANTS

from .focus import FAULTS


def make_env(device, seed=8642, sweep=False):
  cfg = load_env_cfg("Snowboard-Freestyle-G1", play=True)
  params = cfg.events["reset_rider"].params
  cfg.scene.num_envs = len(params["tricks"]) * (VARIANTS if sweep else 2)
  cfg.seed = seed
  if sweep:
    params["sweep_variants"] = True
  params["balanced_eval"] = True
  cfg.actions["snow"].cuda_graph = torch.device(device).type == "cuda"
  return ManagerBasedRlEnv(cfg, device=device)


@torch.no_grad()
def probe(env, policy):
  s = snow(env)
  if s.contact_faults is None:
    s.contact_faults = torch.zeros(env.num_envs, 3, device=env.device, dtype=torch.bool)
    s.last_faults = torch.zeros(env.num_envs, len(FAULTS), device=env.device, dtype=torch.bool)
  faults = torch.zeros_like(s.last_faults)
  obs, _ = env.reset()
  alive = torch.ones_like(s.trick_done)
  jumped, landed, post, grabbed, clean = [torch.zeros_like(alive) for _ in range(5)]
  required = s.has_grab.clone()
  # Joint target and joint position changes per control step in flight (rad).
  robot, scale = env.scene["robot"].data, env.action_manager.get_term("joint_pos").scale
  last, jerk = None, torch.zeros(3, device=env.device)
  for i in range(env.max_episode_length):
    action = policy(obs["actor"])
    obs, _, term, timeout, _ = env.step(action)
    now = (action * scale, robot.joint_pos.clone(), s.airborne & ~s.trick_done & ~(term | timeout))
    if last is not None:
      flying = (alive & now[2] & last[2]).float()
      steps = [(a - b).square().mean(-1) for a, b in zip(now[:2], last[:2])]
      jerk += torch.stack([*((x * flying).sum() for x in steps), flying.sum()])
    last = now
    # mjlab resets terminal rows inside step. Read their pre-reset verdict once.
    ended = alive & (term | timeout)
    faults |= ended[:, None] & s.last_faults
    clean |= ended & s.last_clean & ~term
    alive &= ~(term | timeout)
    jumped |= alive & (s.air_time > 0.5)
    landed |= alive & s.trick_done
    post |= alive & (s.since_landing >= 0.5)
    grabbed |= alive & s.trick_done & required & s.grab_ok
    if i % 10 == 9 and not alive.any():
      break
  score = int(clean.sum()), int(post.sum())
  n = env.num_envs
  summary = (f"jumped={int(jumped.sum())}/{n} landed={int(landed.sum())}/{n} "
             f"post0.5s={score[1]}/{n} grabs={int(grabbed.sum())}/{int(required.sum())} "
             f"clean={score[0]}/{n}")
  if alive.any():
    raise RuntimeError("Incomplete full-start probe")
  summary += " " + " ".join(f"{k}={v}" for k, v in zip(FAULTS, faults.sum(0).tolist()))
  commanded, moved = (jerk[:2] / jerk[2].clamp(min=1)).sqrt().tolist()
  summary += f" air_command_step={commanded:.3f} air_joint_step={moved:.3f}"
  summary += f" rotation_only={int((faults[:, 4] & (faults.sum(1) == 1)).sum())}"
  return score, summary, faults


def evaluate(env, policy):
  return probe(env, policy)[:2]
