"""Task configurations. All tasks share observations and actions, so a checkpoint from
an easier task can be fine-tuned on a harder one."""

from __future__ import annotations

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as emdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import mdp
from .park import ParkCfg, add_park_visuals
from .reference import CLIP_PARTS
from .robot import get_robot_cfg
from .snow import BoardCfg
from .tricks import CORKS, GRABS, SPINS, STRAIGHTS, TRICKS

STEP_DT = 0.02
OBS_HISTORY = 5


def _base_cfg(play: bool) -> ManagerBasedRlEnvCfg:
  park, board = ParkCfg(), BoardCfg()

  def terms(noise: bool) -> dict[str, ObservationTermCfg]:
    n = lambda a: Unoise(n_min=-a, n_max=a) if noise else None  # noqa: E731
    sensor = lambda name: {"sensor_name": f"robot/{name}"}  # noqa: E731
    h = OBS_HISTORY
    return {
      "base_ang_vel": ObservationTermCfg(func=emdp.builtin_sensor, params=sensor("imu_ang_vel"), noise=n(0.1), history_length=h),
      "projected_gravity": ObservationTermCfg(func=emdp.projected_gravity, noise=n(0.02), history_length=h),
      "joint_pos": ObservationTermCfg(func=emdp.joint_pos_rel, noise=n(0.01), history_length=h),
      "joint_vel": ObservationTermCfg(func=emdp.joint_vel_rel, noise=n(0.5), history_length=h),
      "actions": ObservationTermCfg(func=emdp.last_action, history_length=h),
      "reference": ObservationTermCfg(func=mdp.reference_state),
      "heading": ObservationTermCfg(func=mdp.heading_error, noise=n(0.02)),
    }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=1,
      env_spacing=0.0,
      extent=2.0,
      entities={"robot": get_robot_cfg(board)},
      spec_fn=lambda spec: add_park_visuals(spec, park),
    ),
    observations={
      "actor": ObservationGroupCfg(terms=terms(True), enable_corruption=not play),
      "critic": ObservationGroupCfg(terms=terms(False)),
    },
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=G1_ACTION_SCALE,
        use_default_offset=True,
      ),
      "snow": mdp.SnowActionCfg(entity_name="robot", park=park, board=board, randomize_physics=not play),
    },
    events={"reset_rider": EventTermCfg(func=mdp.reset_rider, mode="reset", params={})},
    rewards={
      "alive": RewardTermCfg(func=emdp.is_alive, weight=1.0),
      "fell": RewardTermCfg(func=emdp.is_terminated, weight=-2.0 / STEP_DT),
      "lane": RewardTermCfg(func=mdp.lane_tracking, weight=1.0),
      "upright": RewardTermCfg(func=mdp.upright_on_snow, weight=1.0),
      "alignment": RewardTermCfg(func=mdp.board_alignment, weight=0.5),
      "stance": RewardTermCfg(func=mdp.stance, weight=0.5),
      "action_rate": RewardTermCfg(func=emdp.action_rate_l2, weight=-0.12),
      "joint_limits": RewardTermCfg(func=emdp.joint_pos_limits, weight=-2.0),
    },
    terminations={
      "time_out": TerminationTermCfg(func=emdp.time_out, time_out=True),
      "finished": TerminationTermCfg(func=mdp.finished, time_out=True),
      "fell": TerminationTermCfg(func=mdp.BodyInSnow),
      "left_lane": TerminationTermCfg(func=mdp.left_lane),
      "nan": TerminationTermCfg(func=emdp.nan_detection),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot",
      body_name="torso_link", distance=4.0, elevation=-12.0, azimuth=60.0,
      width=960, height=540, max_extra_envs=0,
    ),
    sim=SimulationCfg(
      nconmax=30, njmax=380,
      mujoco=MujocoCfg(timestep=0.002, iterations=10, ls_iterations=20),
    ),
    decimation=10,
    episode_length_s=15.0,
  )


def ride_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Ride a plain slope toward the centerline at a fixed target speed."""
  cfg = _base_cfg(play)
  cfg.actions["snow"].lane_offset_range = (0.0, 0.0)
  cfg.actions["snow"].speed_range = (7.5, 7.5)
  cfg.rewards["speed"] = RewardTermCfg(func=mdp.speed_tracking, weight=1.0)
  cfg.rewards["contact"] = RewardTermCfg(func=mdp.snow_contact, weight=0.5)
  cfg.events["reset_rider"].params = {"x_range": (0.0, 30.0) if not play else (0.0, 1.0)}
  return cfg


def _air_cfg(play: bool, tricks, midair: float) -> ManagerBasedRlEnvCfg:
  cfg = _base_cfg(play)
  cfg.episode_length_s = 10.0
  cfg.actions["snow"].lane_offset_range = (0.0, 0.0)
  cfg.actions["snow"].play_reference = True
  cfg.rewards["speed"] = RewardTermCfg(func=mdp.downhill_speed, weight=1.0)
  cfg.rewards["landing"] = RewardTermCfg(func=mdp.landing, weight=5.0 / STEP_DT)
  cfg.rewards["rode_away"] = RewardTermCfg(func=mdp.rode_away, weight=1.5)
  # The clips replace the fixed riding stance as the pose target.
  del cfg.rewards["stance"]
  cfg.rewards["reference_pose"] = RewardTermCfg(func=mdp.reference_pose, weight=2.5)
  cfg.rewards["reference_rotation"] = RewardTermCfg(func=mdp.reference_rotation, weight=2.0)
  cfg.rewards["air_smoothness"] = RewardTermCfg(func=mdp.air_action_rate, weight=-0.75)
  if any(CLIP_PARTS[TRICKS[t].clip][1] for t in tricks):
    cfg.rewards["grab"] = RewardTermCfg(func=mdp.grab, weight=8.0)
  if any(TRICKS[t].turns for t in tricks):
    cfg.rewards["trick_progress"] = RewardTermCfg(func=mdp.trick_progress, weight=5.0 / STEP_DT)
  last = len(ParkCfg().kicker_heights) - 1
  cfg.events["reset_rider"].params = {
    "lanes": (last, last), "curriculum": False,
    "x_range": (0.4, 0.6), "speed_range": (3.4, 3.6), "tricks": tuple(tricks),
    "midair_prob": 0.0 if play else midair, "switch_prob": 0.0,
    "return_sampling": not play,
  }
  return cfg


def jump_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Straight airs, on Big Air."""
  return _air_cfg(play, STRAIGHTS, midair=0.3)


def grab_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Straight airs with seven different grabs."""
  return _air_cfg(play, GRABS, midair=0.5)


def spin_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """180 to 720 in both directions on Big Air."""
  return _air_cfg(play, SPINS, midair=0.5)


def backflip_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _air_cfg(play, ("wildcat",), midair=0.6)


def cork_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Off-axis spins, with and without grabs."""
  return _air_cfg(play, CORKS, midair=0.6)


def freestyle_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The whole trick pool."""
  return _air_cfg(play, TRICKS, midair=0.5)


def ppo_cfg(max_iterations: int) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.6, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
      entropy_coef=0.005, num_learning_epochs=5, num_mini_batches=4,
      learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95,
      desired_kl=0.01, max_grad_norm=1.0,
    ),
    # One experiment name, so --agent.resume can pick up another task's run.
    experiment_name="g1_snowboard",
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=max_iterations,
  )
