"""G1 motors with Unitree's measured torque-speed curves.

mjlab's G1 clamps torque at one value for any joint speed. Real motors lose torque
above a knee speed and give none at their no-load speed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1


def torque_speed_clip(torque, vel, drive, brake, knee, no_load):
  """Unitree's curve. drive limits torque along the motion, brake against it.

  Both hold up to the knee speed and fall linearly to zero at the no-load speed.
  """
  peak = torch.where(torque * vel > 0, drive, brake)
  limit = peak * ((no_load - vel.abs()) / (no_load - knee)).clamp(0.0, 1.0)
  return torque.clamp(-limit, limit)


@dataclass(kw_only=True)
class G1MotorCfg(IdealPdActuatorCfg):
  drive: float
  """Peak torque with torque and speed in the same direction (N m)."""
  brake: float
  """Peak torque with torque and speed in opposite directions (N m)."""
  knee: float
  """Highest speed with full torque (rad/s)."""
  no_load: float
  """Speed at which torque reaches zero (rad/s)."""

  def build(self, entity, target_ids, target_names):
    return G1Motor(self, entity, target_ids, target_names)


class G1Motor(IdealPdActuator):
  _curve = ("drive", "brake", "knee", "no_load")
  param_names = ("stiffness", "damping", *_curve)

  @staticmethod
  def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
    torque = pd_torque(params["stiffness"], params["damping"], cmd)
    return torque_speed_clip(torque, cmd.vel, *(params[k] for k in G1Motor._curve))

  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    for name in self._curve:
      setattr(self, name, torch.full_like(self.stiffness, getattr(self.cfg, name)))


# From unitree_rl_lab's unitree_actuators.py: Y1, Y2, X1 and X2.
N7520_14 = dict(drive=71.0, brake=83.3, knee=22.63, no_load=35.52)
N7520_22 = dict(drive=111.0, brake=131.0, knee=14.5, no_load=22.7)
N5020_16 = dict(drive=24.8, brake=31.9, knee=30.86, no_load=40.13)
W4010_25 = dict(drive=4.8, brake=8.6, knee=15.3, no_load=24.76)


def _motor(old, curve, count=1) -> G1MotorCfg:
  """Same joints, gains and armature as mjlab's position actuator."""
  curve = curve | {k: count * curve[k] for k in ("drive", "brake")}
  return G1MotorCfg(
    target_names_expr=old.target_names_expr, stiffness=old.stiffness, damping=old.damping,
    armature=old.armature, effort_limit=curve["brake"], **curve,
  )


ARTICULATION = replace(g1.G1_ARTICULATION, actuators=(
  _motor(g1.G1_ACTUATOR_5020, N5020_16),
  _motor(g1.G1_ACTUATOR_7520_14, N7520_14),
  _motor(g1.G1_ACTUATOR_7520_22, N7520_22),
  _motor(g1.G1_ACTUATOR_4010, W4010_25),
  # Two motors drive these through a linkage. As in mjlab, assume a 1:1 ratio.
  _motor(g1.G1_ACTUATOR_WAIST, N5020_16, 2),
  _motor(g1.G1_ACTUATOR_ANKLE, N5020_16, 2),
))
