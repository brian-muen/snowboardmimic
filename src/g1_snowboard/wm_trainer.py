"""Train a policy by backpropagating through imagined rollouts (see world_model.py)."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .mdp import snow
from .returns import lambda_returns
from .world_model import (
  J, RIDER, STATE_DIM, Imagination, Normalizer, WorldModel, mlp, read_history, read_rider, read_state,
)


@dataclass
class TrainCfg:
  """Defaults follow SuperMimic's Table A.5 unless noted."""

  horizon: int = 32
  gamma: float = 0.99
  lam: float = 0.95
  model_window: int = 8
  model_batches: int = 10
  model_batch_size: int = 2048
  policy_batch_size: int = 4096
  critic_epochs: int = 5
  critic_minibatches: int = 4
  lr: float = 2e-4
  final_lr_factor: float = 0.03
  collect_steps: int = 5
  updates: int = 2
  """Policy updates after every collect_steps steps."""
  buffer_steps: int = 1000
  action_noise: float = 0.1
  noisy_share: float = 0.5
  """Share of envs that explore; the rest act deterministically (from XSoma)."""
  warmup_iterations: int = 200
  """Fit only the world model first (ours)."""
  step_grad_clip: float = 4.0
  """Per imagined step, cap each rollout's gradient at this multiple of the median, so
  hard impacts do not dominate the update (as in XMimic's released code)."""
  model_hidden: tuple[int, ...] = (2048, 2048, 2048)
  policy_hidden: tuple[int, ...] = (1024, 512, 256)
  critic_hidden: tuple[int, ...] = (512, 256, 128)
  failure_directed: bool = False
  fused_returns: bool = False
  compile: bool = False
  """Compile model, imagination and critic steps with torch.compile."""


def _tracked(x: torch.Tensor) -> torch.Tensor:
  """Give recurrent inputs one autograd signature at every step.

  torch.compile builds a separate graph for each pattern of requires_grad. The
  imagined step takes minutes to compile, and its first steps differ only in this.
  """
  if x.is_floating_point() and not x.requires_grad:
    return x.detach().requires_grad_()
  return x


class _ClipStepGrad(torch.autograd.Function):
  """Median-relative per-step gradient clip without Python hooks (torch.compile-safe)."""

  @staticmethod
  def forward(ctx, x: torch.Tensor, scale: float):
    ctx.scale = scale
    return x

  @staticmethod
  def backward(ctx, g: torch.Tensor):
    size = g.norm(dim=-1, keepdim=True)
    limit = ctx.scale * size.median()
    clipped = torch.nan_to_num(g * (limit / size.clamp(min=1e-12)).clamp(max=1.0))
    return clipped, None


def default_horizon(task: str) -> int:
  """32 steps (0.64 s) for plain riding; 48 steps (0.96 s) for kicker/trick tasks."""
  return 32 if "Ride" in task else 48


class Policy(nn.Module):
  def __init__(self, obs_dim: int, hidden, device):
    super().__init__()
    self.norm = Normalizer(obs_dim)
    self.net = mlp([obs_dim, *hidden, J], nn.ELU, norm=False, last_gain=0.01)
    self.to(device)

  def forward(self, obs):
    x = self.norm(obs).clamp(-10, 10)
    with torch.autocast(obs.device.type, torch.bfloat16, enabled=obs.is_cuda):
      y = self.net(x)
    return y.float()

  @staticmethod
  def load(path: str, device: str) -> Policy:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    weights = ckpt["policy"]
    policy = Policy(len(weights["norm.mean"]), ckpt["cfg"]["policy_hidden"], device)
    policy.load_state_dict(weights)
    return policy


class Replay:
  """The last `steps` control steps of every env."""

  def __init__(self, steps: int, n: int, rider: dict, hist_len: int, hist_dim: int, device):
    self.steps, self.n, self.device, self.at, self.size = steps, n, device, 0, 0
    self.hist_len, self.hist_dim = hist_len, hist_dim
    z = lambda *shape, dtype=torch.float: torch.zeros(steps, n, *shape, dtype=dtype, device=device)  # noqa: E731
    self.data = {
      "state": z(STATE_DIM), "action": z(J), "previous": z(J),
      "hist_frame": z(hist_dim), "ended": z(dtype=torch.bool),
    }
    self.rider = {k: z(*v.shape[1:], dtype=v.dtype) for k, v in rider.items()}

  def add(self, rider: dict, **values):
    for k, v in values.items():
      self.data[k][self.at] = v
    for k, v in rider.items():
      self.rider[k][self.at] = v
    self.at, self.size = (self.at + 1) % self.steps, min(self.size + 1, self.steps)

  def windows(self, batch: int, length: int):
    """States (B, length + 1, ...), actions (B, length, ...) valid mask and initial dynamics."""
    if self.size <= length:
      raise ValueError("not enough steps stored")
    offsets = torch.arange(length + 1, device=self.device)
    t = torch.randint(self.size - length, (batch,), device=self.device)
    t = ((self.at - self.size + t)[:, None] + offsets) % self.steps
    e = torch.randint(self.n, (batch, 1), device=self.device)
    valid = ~self.data["ended"][t[:, :-1], e].any(-1)
    return self.data["state"][t, e], self.data["action"][t[:, :-1], e], valid, self.rider["dynamics"][t[:, 0], e[:, 0]]

  def starts(self, batch: int):
    pos = torch.randint(self.size, (batch,), device=self.device)
    t = (self.at - self.size + pos) % self.steps
    e = torch.randint(self.n, (batch,), device=self.device)
    if self.hist_len > 0:
      slots = torch.arange(self.hist_len, device=self.device)
      p = (pos[:, None] - (self.hist_len - 1 - slots)).clamp(min=0)
      ring = (self.at - self.size + p) % self.steps
      stale = self.data["ended"][ring[:, :-1], e[:, None]].flip(1).cumsum(1).flip(1) > 0
      first = stale.long().sum(1)
      ring = ring.gather(1, torch.maximum(slots[None], first[:, None]))
      history = self.data["hist_frame"][ring, e[:, None]]
    else:
      history = torch.empty(batch, 0, 0, device=self.device)
    return (self.data["state"][t, e], {k: v[t, e] for k, v in self.rider.items()},
            self.data["previous"][t, e], history)


class Trainer:
  def __init__(self, env, cfg: TrainCfg, iterations: int):
    self.probe_env = None
    self.env, self.cfg, self.iterations = env, cfg, iterations
    dev, n = env.device, env.num_envs
    self.obs = env.reset()[0]["actor"]
    self.action = torch.zeros(n, J, device=dev)
    self.imagination = im = Imagination(env)
    self.model = WorldModel(env, cfg.model_hidden)
    self.policy = Policy(self.obs.shape[1], cfg.policy_hidden, dev)
    im.set(read_state(env), read_rider(env), self.action)
    critic_dim = self.obs.shape[1] + im.privileged().shape[1]
    self.critic_norm = Normalizer(critic_dim).to(dev)
    self.critic = mlp([critic_dim, *cfg.critic_hidden, 1], nn.ELU, norm=True, last_gain=0.0).to(dev)
    adam = lambda m, **k: torch.optim.Adam(m.parameters(), lr=cfg.lr, **k)  # noqa: E731
    self.optimizers = {
      "model": adam(self.model), "policy": adam(self.policy, betas=(0.9, 0.95)),
      "critic": adam(self.critic)}
    self.replay = Replay(cfg.buffer_steps, n, read_rider(env), im.hist_len, im.hist_dim, dev)
    self.noisy = torch.arange(n, device=dev)[:, None] < cfg.noisy_share * n
    self.iteration, self.env_steps, self.skipped = 0, 0, 0
    self._is_cuda = torch.device(dev).type == "cuda"
    if cfg.compile:
      # Recurrent steps retain tensors for backward. CUDA graph replay can overwrite them.
      kw = {"mode": "default", "fullgraph": True} if self._is_cuda else {
        "backend": "aot_eager", "fullgraph": True}
      self._model_step_fn = torch.compile(self._model_step, **kw)
      self._imagine_step_fn = torch.compile(self._imagine_step, **kw)
      self._critic_loss_fn = torch.compile(self._critic_loss, **kw)
    else:
      self._model_step_fn = self._model_step
      self._imagine_step_fn = self._imagine_step
      self._critic_loss_fn = self._critic_loss

  def _mark_step(self):
    if self._is_cuda and self.cfg.compile:
      torch.compiler.cudagraph_mark_step_begin()

  # The three phases.

  @torch.no_grad()
  def collect(self, steps: int) -> dict[str, float]:
    env, logs = self.env, {}
    for _ in range(steps):
      state, rider = read_state(env), read_rider(env)
      hist_frame = read_history(env)[:, -1] if self.imagination.hist_len > 0 else state[:, :0]
      self.policy.norm.update(self.obs)
      noise = self.cfg.action_noise * torch.randn_like(self.action)
      action = self.policy(self.obs) + torch.where(self.noisy, noise, 0.0)
      obs, reward, terminated, timeout, extras = env.step(action)
      ended = terminated | timeout
      self.replay.add(rider, state=state, action=action, previous=self.action,
                      hist_frame=hist_frame, ended=ended)
      going = ~ended
      after = read_state(env)
      self.model.inputs.update(self.model.features(state, action, rider["dynamics"]), mask=going)
      self.model.outputs.update(self.model.change(state, after), mask=going)
      self.obs = obs["actor"]
      self.action = torch.where(ended[:, None], 0.0, action)
      self.env_steps += env.num_envs
      logs.setdefault("Sim/reward", []).append(reward.mean().item())
      for k, v in extras.get("log", {}).items():
        logs.setdefault(k, []).append(float(v))
    return {k: sum(v) / len(v) for k, v in logs.items()}

  def _model_step(self, s: torch.Tensor, action: torch.Tensor, target: torch.Tensor, dynamics):
    s_next = self.model(s, action, dynamics)
    e = self.model.error(s_next, target)
    # Linear tails: impacts are rare, large and not fully predictable.
    err = nn.functional.smooth_l1_loss(e, torch.zeros_like(e), reduction="none").mean(-1)
    return s_next, err

  def fit_model(self) -> float:
    total = 0.0
    for _ in range(self.cfg.model_batches):
      states, actions, valid, dynamics = self.replay.windows(self.cfg.model_batch_size, self.cfg.model_window)
      s, loss = states[:, 0], torch.zeros(len(states), device=states.device)
      for t in range(self.cfg.model_window):
        self._mark_step()
        s, err = self._model_step_fn(_tracked(s), actions[:, t], states[:, t + 1], dynamics)
        loss = loss + err
      mask = valid.to(loss.dtype)
      loss = (loss * mask).sum() / (mask.sum().clamp(min=1.0) * self.cfg.model_window)
      self._step("model", self.model, loss)
      total += loss.item()
    return total / self.cfg.model_batches

  def _clipped_model(self, s: torch.Tensor, a: torch.Tensor, dynamics) -> torch.Tensor:
    return _ClipStepGrad.apply(self.model(s, a, dynamics), self.cfg.step_grad_clip)

  def _imagine_step(
    self, state: torch.Tensor, rider_vals: tuple[torch.Tensor, ...],
    prev_action: torch.Tensor, history: torch.Tensor, obs_noise_t: torch.Tensor,
  ):
    im = self.imagination
    im.set(state, dict(zip(RIDER, rider_vals, strict=True)), prev_action, history=history)
    obs = im.observe(noise=False)
    critic_in = torch.cat([obs, im.privileged()], -1)
    action = self.policy(obs + obs_noise_t)
    im.advance(action, self._clipped_model)
    done = im.termination()
    reward = im.reward(done)
    next_rider = tuple(getattr(im.snow, k) for k in RIDER)
    return im.state, next_rider, action, im.history, critic_in, reward, done

  def imagine(self):
    """Roll the policy out in the model. Returns the objective and critic data."""
    c, im = self.cfg, self.imagination
    state, rider, prev_action, history = self.replay.starts(c.policy_batch_size)
    obs_noise = im.sample_obs_noise(c.horizon, len(state))
    rider_vals = tuple(rider[k] for k in RIDER)
    survive = torch.ones(len(state), device=state.device)
    objective = torch.zeros(len(state), device=state.device)
    inputs, rewards, dones = [], [], []
    for t in range(c.horizon):
      self._mark_step()
      state, prev_action, history = map(_tracked, (state, prev_action, history))
      rider_vals = tuple(map(_tracked, rider_vals))
      state, rider_vals, prev_action, history, critic_in, reward, done = self._imagine_step_fn(
        state, rider_vals, prev_action, history, obs_noise[t]
      )
      inputs.append(critic_in.detach())
      objective = objective + (c.gamma**t) * survive * reward
      survive = survive * (1 - done)
      rewards.append(reward.detach()), dones.append(done.detach())
    im.set(state, dict(zip(RIDER, rider_vals, strict=True)), prev_action, history=history)
    last_in = torch.cat([im.observe(noise=False), im.privileged()], -1)
    inputs.append(last_in.detach())
    value = self.critic(self.critic_norm(last_in))[:, 0]
    objective = (objective + (c.gamma**c.horizon) * survive * value).mean()
    inputs, rewards, dones = torch.stack(inputs), torch.stack(rewards), torch.stack(dones)
    parts = {"Imagined/reward": rewards.mean().item(),
             "Imagined/falls_per_s": dones.mean().item() / im.step_dt}
    return objective, inputs, rewards, dones, parts

  def _critic_loss(self, x: torch.Tensor, y: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
    err = (self.critic(x)[:, 0] - y).square()
    return (err * alive).sum() / alive.sum().clamp(min=1.0)

  def improve_policy(self) -> dict[str, float]:
    c = self.cfg
    frozen = [*self.model.parameters(), *self.critic.parameters()]
    for p in frozen:
      p.requires_grad_(False)
    objective, inputs, rewards, dones, logs = self.imagine()
    self._step("policy", self.policy, -objective, elementwise=0.1)
    for p in frozen:
      p.requires_grad_(True)

    # Critic: lambda-returns over the same rollouts (fixed shapes with alive mask).
    self.critic_norm.update(inputs)
    with torch.no_grad():
      x = self.critic_norm(inputs)
      values = self.critic(x)[..., 0]
      targets = lambda_returns(rewards, dones, values, c.gamma, c.lam, fused=c.fused_returns)
      alive = torch.cat([torch.ones_like(dones[:1]), (1 - dones[:-1]).cumprod(0)]).reshape(-1)
      x = x[:-1].reshape(-1, x.shape[-1])
      y = targets.reshape(-1)
    loss = torch.zeros((), device=x.device)
    for _ in range(c.critic_epochs):
      for i in torch.randperm(len(x), device=x.device).chunk(c.critic_minibatches):
        self._mark_step()
        loss = self._critic_loss_fn(x[i], y[i], alive[i])
        self._step("critic", self.critic, loss)
    return logs | {"Imagined/objective": objective.item(), "Loss/critic": loss.item()}

  def _step(self, name, module, loss, elementwise=None):
    opt = self.optimizers[name]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    size = nn.utils.clip_grad_norm_(module.parameters(), 1.0)
    if not torch.isfinite(size):
      self.skipped += 1
      return
    if elementwise:
      nn.utils.clip_grad_value_(module.parameters(), elementwise)
    opt.step()

  # The loop.

  def refresh_failures(self):
    from .evaluation import make_env, probe
    from .focus import FailureStarts

    # Rebuild on resume, including from checkpoints predating this sampler.
    device = torch.device(self.env.device)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
      if self.probe_env is None:
        self.probe_env = make_env(self.env.device, seed=271828, sweep=True)
      torch.manual_seed(271828 + self.iteration)
      _, summary, faults = probe(self.probe_env, self.policy)
    tricks = self.probe_env.cfg.events["reset_rider"].params["tricks"]
    snow(self.env).focus = FailureStarts.from_sweep(tricks, faults)
    print(f"TRAIN_PROBE {self.iteration} {summary}", flush=True)

  def iterate(self) -> dict[str, float]:
    c = self.cfg
    if (c.failure_directed and self.iteration >= c.warmup_iterations
        and (self.probe_env is None or self.iteration % 200 == 0)):
      self.refresh_failures()
    if self.replay.size <= c.model_window:
      self.collect(c.model_window + 1 - self.replay.size)
    f = c.final_lr_factor
    done = min(self.iteration / max(self.iterations, 1), 1.0)
    lr = c.lr * (f + (1 - f) * 0.5 * (1 + math.cos(math.pi * done)))
    for opt in self.optimizers.values():
      for group in opt.param_groups:
        group["lr"] = lr
    logs = self.collect(c.collect_steps)
    for _ in range(c.updates):
      logs["Loss/model"] = self.fit_model()
      if self.iteration >= c.warmup_iterations:
        logs |= self.improve_policy()
    self.iteration += 1
    return logs

  def save(self, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
      "cfg": asdict(self.cfg), "iteration": self.iteration, "env_steps": self.env_steps,
      "policy": self.policy.state_dict(), "model": self.model.state_dict(),
      "critic": self.critic.state_dict(), "critic_norm": self.critic_norm.state_dict(),
      "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()},
      "lane": snow(self.env).lane,
      "dynamics_ranges": snow(self.env).cfg.dynamics_ranges if snow(self.env).cfg.randomize_physics else None,
    }, path)

  def load(self, path: str):
    """Continue from a checkpoint, of this or another task. The replay refills."""
    d = torch.load(path, map_location=self.env.device, weights_only=True)
    if not {"critic", "critic_norm", "optimizers", "model", "policy"} <= d.keys():
      raise ValueError("Training requires a full checkpoint such as ride_latest.pt, not a policy export")
    # Legacy checkpoints have no context columns. Zero weights preserve the
    # nominal predictions. Keep actor Adam state and restart the widened optimizers.
    legacy = d["model"]["inputs.mean"].numel() + 3 == self.model.inputs.mean.numel()
    if legacy:
      for module, prefix in (("model", "inputs."), ("critic_norm", "")):
        for stat in ("mean", "var"):
          key = prefix + stat
          d[module][key] = nn.functional.pad(d[module][key], (0, 3), value=float(stat == "var"))
      for module, key in (("model", "net.0.weight"), ("critic", "0.weight")):
        d[module][key] = nn.functional.pad(d[module][key], (0, 3))
    # Support warm-starting when 2 heading dims are added at the end of actor obs.
    old_obs = d["policy"]["norm.mean"].numel()
    new_obs = self.policy.norm.mean.numel()
    added_obs = new_obs - old_obs
    if added_obs > 0 and d["critic_norm"]["mean"].numel() + added_obs == self.critic_norm.mean.numel():
      for stat in ("mean", "var"):
        key = f"norm.{stat}"
        d["policy"][key] = nn.functional.pad(d["policy"][key], (0, added_obs), value=float(stat == "var"))
        c_old = d["critic_norm"][stat]
        pad = torch.full((added_obs,), float(stat == "var"), device=c_old.device, dtype=c_old.dtype)
        d["critic_norm"][stat] = torch.cat([c_old[:old_obs], pad, c_old[old_obs:]])
      d["policy"]["net.0.weight"] = nn.functional.pad(d["policy"]["net.0.weight"], (0, added_obs))
      cw = d["critic"]["0.weight"]
      z = torch.zeros((cw.shape[0], added_obs), device=cw.device, dtype=cw.dtype)
      d["critic"]["0.weight"] = torch.cat([cw[:, :old_obs], z, cw[:, old_obs:]], dim=1)
    for name in ("policy", "model", "critic", "critic_norm"):
      getattr(self, name).load_state_dict(d[name])
    for k, o in self.optimizers.items():
      if (legacy and k != "policy") or (added_obs > 0 and k != "model"):
        o.state.clear()
      else:
        o.load_state_dict(d["optimizers"][k])

  def train(self, log_dir: Path, minutes: float | None, save_every: int = 500, log_every: int = 10):
    from torch.utils.tensorboard import SummaryWriter

    writer, start, history = SummaryWriter(str(log_dir)), time.time(), {}
    while self.iteration < self.iterations:
      for k, v in self.iterate().items():
        history.setdefault(k, []).append(v)
      elapsed = (time.time() - start) / 60
      if self.iteration % log_every == 0:
        means = {k: sum(v) / len(v) for k, v in history.items()}
        for k, v in means.items():
          writer.add_scalar(k, v, self.iteration)
        writer.add_scalar("Time/minutes", elapsed, self.iteration)
        writer.add_scalar("Time/env_steps", self.env_steps, self.iteration)
        show = ("Loss/model", "Sim/reward", "Imagined/reward", "Snow/trick_success", "Snow/fall_rate", "Snow/lane")
        print(f"it {self.iteration} {elapsed:.1f} min {self.env_steps / 1e6:.1f}M steps "
              + " ".join(f"{k.split('/')[1]}={means[k]:.3f}" for k in show if k in means)
              + (f" skipped={self.skipped}" if self.skipped else ""), flush=True)
        history = {}
      if self.iteration % save_every == 0:
        self.save(log_dir / f"model_{self.iteration}.pt")
      if minutes is not None and elapsed > minutes:
        break
    self.save(log_dir / "model_final.pt")
    writer.close()
    if self.probe_env is not None:
      self.probe_env.close()
      self.probe_env = None
