"""Imagination agrees with the simulator, and gradients flow through it."""

import mjlab.tasks  # noqa: F401
import pytest
import torch
from test_env import make

from g1_snowboard.world_model import Imagination, WorldModel, read_history, read_rider, read_state
from g1_snowboard.wm_trainer import Policy, TrainCfg, Trainer, default_horizon

SMALL = dict(
  model_hidden=(64, 64), policy_hidden=(64, 64), critic_hidden=(32, 32), model_batches=2,
  model_batch_size=64, policy_batch_size=32, buffer_steps=40, horizon=8)


@pytest.mark.parametrize("task", ["Ride", "Freestyle"])
def test_observations_match_the_simulator(task):
  env = make(task, n=64, **({} if task == "Ride" else {"midair_prob": 0.6}))
  env.reset()
  im, action = Imagination(env), torch.zeros(64, 29)
  for _ in range(10):
    action = 0.3 * torch.randn(64, 29)
    obs, _, term, timeout, _ = env.step(action)
  # The critic sees the noise-free observation (including the 5-frame history).
  im.set(read_state(env), read_rider(env), action, history=read_history(env))
  keep = ~(term | timeout)
  diff = (im.observe(noise=False) - obs["critic"])[keep].abs().max(0).values
  assert keep.sum() > 30
  assert diff.max() < 2e-3, diff.topk(5)
  # Stepping Imagination forward over the history window keeps history aligned with the sim.
  alive = keep.clone()
  for _ in range(6):
    action = 0.2 * torch.randn(64, 29)
    obs, _, term, timeout, _ = env.step(action)
    after = read_state(env)
    im.advance(action, lambda s, a, dynamics, after=after: after)
    alive &= ~(term | timeout)
  assert alive.sum() > 15
  err = (im.observe(noise=False) - obs["critic"])[alive].abs()
  assert err.max() < 2e-3
  env.close()


@pytest.mark.parametrize("task", ["Ride", "Freestyle"])
def test_rewards_match_the_simulator(task):
  """Fed the simulator's own next states, imagination gives the simulator's rewards."""
  env = make(task, n=128, **({} if task == "Ride" else {"midair_prob": 0.6}))
  env.reset()
  im, names = Imagination(env), env.reward_manager.active_terms
  before, ours, theirs = torch.zeros(128, 29), [], []
  for _ in range(40):
    state, rider = read_state(env), read_rider(env)
    im.set(state, rider, before)
    action = 0.2 * torch.randn(128, 29)
    _, reward, term, timeout, _ = env.step(action)
    after = read_state(env)
    im.advance(action, lambda s, a, dynamics: after)
    done = im.termination()
    keep = ~(term | timeout)
    ours.append(im.reward(done)[keep]), theirs.append(reward[keep])
    before = torch.where(keep[:, None], action, 0.0)
  ours, theirs = torch.cat(ours), torch.cat(theirs)
  error = (ours - theirs).abs()
  print(task, names, "median", error.median(), "p95", error.quantile(0.95), "scale", theirs.std())
  assert error.median() < 0.003
  assert error.quantile(0.95) < 0.03
  assert abs(ours.mean() - theirs.mean()) < 0.01
  env.close()


def test_change_and_integrate_are_inverse():
  env = make("Freestyle", n=64, midair_prob=0.5)
  env.reset()
  model = WorldModel(env, (32,))
  for _ in range(5):
    s = read_state(env)
    _, _, term, timeout, _ = env.step(0.3 * torch.randn(64, 29))
  s1, keep = read_state(env), ~(term | timeout)
  back = model.integrate(s, model.change(s, s1))
  # q and -q are the same rotation.
  flip = torch.sign((back[:, 3:7] * s1[:, 3:7]).sum(-1, keepdim=True))
  back = torch.cat([back[:, :3], flip * back[:, 3:7], back[:, 7:]], -1)
  assert (back - s1)[keep].abs().max() < 2e-3
  env.close()


def test_policy_gradient_matches_finite_differences():
  torch.manual_seed(0)
  env = make("Freestyle", n=16, midair_prob=1.0, lanes=(5, 5), curriculum=False)
  trainer = Trainer(env, TrainCfg(**SMALL, step_grad_clip=1e9), 10)
  trainer.collect(12)
  im, model = trainer.imagination, trainer.model
  state, rider, previous, history = trainer.replay.starts(16)

  def total(x):
    im.set(state.double(), {k: v.double() if v.is_floating_point() else v for k, v in rider.items()},
           previous.double(), history=history.double())
    out = 0.0
    for t in range(3):
      im.advance(x[t], model)
      out = out + sum(v.sum() for k, v in im.reward_terms().items()
                      if k in ("reference_pose", "speed", "lane", "action_rate"))
    return out

  old = torch.get_default_dtype()
  torch.set_default_dtype(torch.float64)
  try:
    model.double()
    k = im.kinematics
    for name, v in vars(k).items():
      if isinstance(v, torch.Tensor) and v.is_floating_point():
        setattr(k, name, v.double())
    ref = im.snow.reference
    for name, v in vars(ref).items():
      if isinstance(v, torch.Tensor) and v.is_floating_point():
        setattr(ref, name, v.double())
    im._defaults = tuple(v.double() for v in im._defaults)
    model.snow_model.points = model.snow_model.points.double()
    model.snow_model.tangents = model.snow_model.tangents.double()
    x = (0.1 * torch.randn(3, 16, 29)).requires_grad_()
    grad, = torch.autograd.grad(total(x), x)
    d = torch.randn_like(x)
    with torch.no_grad():
      numeric = (total(x + 1e-6 * d) - total(x - 1e-6 * d)) / 2e-6
    assert torch.isclose((grad * d).sum(), numeric, rtol=1e-2)
  finally:
    torch.set_default_dtype(old)
  env.close()


def test_a_few_updates_run_and_reload(tmp_path):
  """Plumbing only: a tiny model for three iterations."""
  torch.manual_seed(0)
  env = make("Freestyle", n=32)
  trainer = Trainer(env, TrainCfg(**SMALL, warmup_iterations=1), 3)
  before = [p.clone() for p in trainer.policy.parameters()]
  for _ in range(3):
    logs = trainer.iterate()
  assert trainer.skipped == 0
  assert all(torch.isfinite(torch.tensor(v)) for v in logs.values())
  assert any((a != b).any() for a, b in zip(before, trainer.policy.parameters(), strict=True))
  trainer.save(tmp_path / "x.pt")
  trainer.load(str(tmp_path / "x.pt"))
  policy = Policy.load(str(tmp_path / "x.pt"), "cpu")
  assert torch.allclose(policy(trainer.obs), trainer.policy(trainer.obs))
  env.close()


def test_default_horizon():
  assert default_horizon("Snowboard-Ride-G1") == 32
  for task in ("Snowboard-Jump-G1", "Snowboard-Spin-G1", "Snowboard-Backflip-G1",
               "Snowboard-Grab-G1", "Snowboard-Cork-G1", "Snowboard-Freestyle-G1"):
    assert default_horizon(task) == 48


def test_compiled_updates_run():
  """Verify model, imagination and critic compile and step without errors."""
  torch.manual_seed(0)
  env = make("Freestyle", n=32)
  trainer = Trainer(env, TrainCfg(**SMALL, warmup_iterations=1, compile=True), 3)
  before = [p.clone() for p in trainer.policy.parameters()]
  for _ in range(3):
    logs = trainer.iterate()
  assert trainer.skipped == 0
  assert all(torch.isfinite(torch.tensor(v)) for v in logs.values())
  assert any((a != b).any() for a, b in zip(before, trainer.policy.parameters(), strict=True))
  env.close()


def test_return_based_reset_sampling():
  """Low-return tricks are sampled more often while keeping a uniform/historical floor."""
  torch.manual_seed(0)
  env = make("Grab", n=256, lanes=(5, 5), curriculum=False, return_sampling=True)
  env.reset()
  s = env.action_manager.get_term("snow")
  # Simulate finished episodes where trick 0 earned low return and the rest earned high return.
  env.episode_length_buf[:] = 20
  s.trick_idx[:] = torch.arange(256) % len(s._bin_return)
  for v in env.reward_manager._episode_sums.values():
    v[:] = 0.0
  first_key = next(iter(env.reward_manager._episode_sums))
  env.reward_manager._episode_sums[first_key][:] = torch.where(s.trick_idx == 0, 0.0, 10.0)
  env.reset()
  counts = torch.bincount(s.trick_idx, minlength=len(s._bin_return))
  assert counts[0] > counts[1:].float().mean() * 2.0
  assert (counts > 0).all()
  env.close()


def test_future_reference_frames_in_observation():
  """Reference observation includes current + 4 future phase frames on kickers, flat on Ride."""
  env_ride = make("Ride", n=8)
  obs_ride = env_ride.reset()[0]["critic"]
  assert obs_ride.shape[1] == 614
  env_ride.close()

  env = make("Freestyle", n=16, lanes=(5, 5), midair_prob=1.0, curriculum=False)
  obs = env.reset()[0]["critic"]
  assert obs.shape[1] == 614
  im = Imagination(env)
  im.set(read_state(env), read_rider(env), torch.zeros(16, 29), history=read_history(env))
  assert (im.observe(noise=False) - obs).abs().max() < 2e-3
  env.close()


def test_dynamics_are_episode_local_and_privileged():
  from g1_snowboard.mdp import snow
  from mjlab.tasks.registry import load_env_cfg

  assert not load_env_cfg("Snowboard-Ride-G1", play=True).actions["snow"].randomize_physics
  env = make("Ride", n=16)
  trainer = Trainer(env, TrainCfg(**SMALL), 3)
  s = snow(env)
  original = s.dynamics.clone()
  assert (original.abs() <= s.dynamics_ranges).all()
  assert (original.std(0) > 0).all()
  env.reset(env_ids=torch.arange(4))
  assert torch.equal(s.dynamics[4:], original[4:])
  assert not torch.equal(s.dynamics[:4], original[:4])
  trainer.obs = env.reset()[0]["actor"]
  context = s.dynamics.clone()
  trainer.collect(2)
  states, actions, valid, sampled = trainer.replay.windows(32, 1)
  assert valid.all()
  assert torch.equal(context, trainer.replay.rider["dynamics"][0])
  assert torch.equal(context, s.dynamics)
  features = trainer.model.features(states[:, 0], actions[:, 0], sampled)
  assert torch.equal(features[:, -3:], sampled)
  im = trainer.imagination
  state, rider, prev, history = trainer.replay.starts(16)
  im.set(state, rider, prev, history=history)
  obs = im.observe().clone()
  assert torch.equal(im.privileged()[:, -3:], rider["dynamics"])
  im.snow.dynamics.zero_()
  assert torch.equal(im.observe(), obs)
  s.cfg.randomize_physics = False
  env.reset()
  assert not s.dynamics.any()
  env.close()


def test_legacy_checkpoint_adds_neutral_dynamics_columns(tmp_path):
  env = make("Ride", n=8)
  trainer = Trainer(env, TrainCfg(**SMALL), 3)
  path = tmp_path / "legacy.pt"
  trainer.save(path)
  ck = torch.load(path, weights_only=True)
  for module, prefix in (("model", "inputs."), ("critic_norm", "")):
    for stat in ("mean", "var"):
      ck[module][prefix + stat] = ck[module][prefix + stat][:-3]
  weights = (("model", "net.0.weight"), ("critic", "0.weight"))
  for module, key in weights:
    ck[module][key] = ck[module][key][:, :-3]
  torch.save(ck, path)
  before = trainer.policy(trainer.obs).detach()
  trainer.load(path)
  torch.testing.assert_close(trainer.policy(trainer.obs), before)
  for module, key in weights:
    w = getattr(trainer, module).state_dict()[key]
    torch.testing.assert_close(w[:, :-3], ck[module][key])
    assert not w[:, -3:].any()
  torch.save({"policy": ck["policy"]}, path)
  with pytest.raises(ValueError, match="full checkpoint"):
    trainer.load(path)
  env.close()


def test_command_clock_ignores_hidden_flight_state():
  env = make("Freestyle", n=16, midair_prob=1.0)
  env.reset()
  assert set(env.cfg.observations["actor"].terms) == {
    "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "reference", "heading"}
  im = Imagination(env)
  state, rider = read_state(env), read_rider(env)
  action, history = torch.zeros(16, 29), read_history(env)
  im.set(state, rider, action, history=history)
  before = im.observe()
  state[:, :3] += 10
  state[:, 7:10] *= -2
  state[:, -1] += 5
  for key in ("air_time", "ground_time", "rotation", "grab_time", "since_landing", "lane"):
    rider[key].zero_()
  rider["trick_done"].logical_not_()
  im.set(state, rider, action, history=history)
  torch.testing.assert_close(im.observe(), before, rtol=0, atol=0)
  im.snow.command_time += 0.25
  assert not torch.equal(im.observe(), before)
  env.close()


def test_balanced_big_air_eval():
  from g1_snowboard.mdp import snow
  from g1_snowboard.tricks import TRICKS
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  for play in (True, False):
    cfg = load_env_cfg("Snowboard-Freestyle-G1", play=play)
    params = cfg.events["reset_rider"].params
    assert params["lanes"] == (6, 6) and not params["curriculum"]
    assert params["tricks"] == tuple(TRICKS)
    if play:
      assert params["midair_prob"] == 0
      params["balanced_eval"] = True
      params["sweep_variants"] = True
      cfg.scene.num_envs = 128
      env = ManagerBasedRlEnv(cfg, device="cpu")
      env.reset()
      s = snow(env)
      assert (s.trick_idx.bincount() == 4).all() and len(s.trick_idx.unique()) == 32
      assert (s.clip % 4 == torch.arange(128) // 32).all()
      assert not s.command_time.any() and (s.lane == 6).all()
      env.close()


def test_uniform_autograd_inputs_leave_the_policy_gradient_unchanged(monkeypatch):
  from g1_snowboard import wm_trainer
  from g1_snowboard.wm_trainer import TrainCfg, Trainer

  env = make("Freestyle", n=8)
  try:
    cfg = TrainCfg(horizon=4, policy_batch_size=16, buffer_steps=20, model_hidden=(32, 32),
                   policy_hidden=(32, 32), critic_hidden=(32,), warmup_iterations=0)
    trainer = Trainer(env, cfg, 10)
    trainer.collect(12)
    tracked, grads = wm_trainer._tracked, []
    for fn in (tracked, lambda x: x):
      monkeypatch.setattr(wm_trainer, "_tracked", fn)
      torch.manual_seed(3)
      objective, *_ = trainer.imagine()
      grads.append(torch.autograd.grad(objective, list(trainer.policy.parameters())))
    for a, b in zip(*grads):
      torch.testing.assert_close(a, b)
      assert a.isfinite().all()
  finally:
    env.close()
