"""Unitree G1 strapped to a snowboard.

The board is a rigid child of the left foot. The right foot is held by a weld
constraint, which closes the kinematic loop. The rider stands sideways: board nose
towards the robot's left.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  FULL_COLLISION,
  get_spec,
)
from mjlab.entity import EntityCfg
from scipy.optimize import least_squares

from .motors import ARTICULATION
from .snow import BoardCfg

SOLE = np.array([0.04, 0.0, -0.037])  # Sole centre in the ankle_roll_link frame.
BOARD_BODY = "board"


def _yaw(a: float) -> np.ndarray:
  return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def _quat(mat: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, mat.ravel())
  return q


def _foot_in_board(side: str, b: BoardCfg) -> tuple[np.ndarray, np.ndarray]:
  """Pose (pos, mat) of an ankle_roll_link in the board frame."""
  sign = 1.0 if side == "left" else -1.0
  # The robot faces the toe edge (-y), its left foot is towards the nose (+x).
  mat = _yaw(-math.pi / 2 + sign * math.radians(b.duck_deg))
  sole = np.array([sign * b.stance_width / 2, 0.0, b.thickness])
  return sole - mat @ SOLE, mat


def _board_in_left_foot(b: BoardCfg) -> tuple[np.ndarray, np.ndarray]:
  pos, mat = _foot_in_board("left", b)
  return -mat.T @ pos, mat.T


def _add_board_mesh(spec: mujoco.MjSpec, b: BoardCfg) -> None:
  s, w, z = b.profile()
  rows = [(-w, z), (w, z), (w, z + b.thickness), (-w, z + b.thickness)]
  verts = np.stack([np.stack([s, y, zz], -1) for y, zz in rows], 1)  # (41, 4, 3)
  faces = []
  for i in range(len(s) - 1):
    for j in range(4):
      a, c = 4 * i + j, 4 * i + (j + 1) % 4
      faces += [[a, c, a + 4], [c, c + 4, a + 4]]
  last = 4 * (len(s) - 1)
  faces += [[0, 2, 1], [0, 3, 2], [last, last + 1, last + 2], [last, last + 2, last + 3]]
  faces = np.array(faces)
  tri = verts.reshape(-1, 3)[faces]
  volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
  if volume < 0:
    faces = faces[:, ::-1]
  spec.add_mesh(
    name="board", uservert=verts.ravel().tolist(), userface=faces.ravel().tolist(),
    inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
  )


HAND_RADIUS = 0.035
"""Radius of the G1's hand and wrist collision capsules (m)."""


def solid_half_width(b: BoardCfg, x: float) -> float:
  """Half width of the solid board at a station: its flat centre or its tips."""
  s, width, _ = b.profile()
  flat = 0.4 * b.length
  return float(width[np.abs(s) <= flat].mean() if abs(x) <= flat else width[s > flat].mean())


def _add_board_contact(spec: mujoco.MjSpec, body, b: BoardCfg) -> None:
  """Make the board solid to the hands and wrists.

  Boxes follow the flat centre and the upturned tips. Explicit pairs keep the
  boots, which are strapped in, out of contact with it. The arm side uses
  spheres. A capsule can straddle the thin deck, where opposite faces then push
  against each other and lock it. A sphere touches one face, and neighbouring
  spheres overlap, so an edge cannot wedge between them.
  """
  flat = 0.4 * b.length
  tip = b.length / 2
  rise = float(b.rocker(np.array(tip)))
  half = b.thickness / 2
  boxes = [("centre", [flat, solid_half_width(b, 0.0), half], [0, 0, half], 0.0)]
  for name, sign in (("nose", 1), ("tail", -1)):
    boxes.append((name, [(tip - flat) / 2, solid_half_width(b, tip), half],
                  [sign * (tip + flat) / 2, 0, rise / 2 + half],
                  -sign * math.atan2(rise, tip - flat)))
  invisible = dict(contype=0, conaffinity=0, group=3, density=0)
  for name, size, pos, pitch in boxes:
    body.add_geom(
      name=f"board_{name}_solid", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos,
      quat=[math.cos(pitch / 2), 0, math.sin(pitch / 2), 0], **invisible,
    )
  for side, y in (("left", -0.02), ("right", 0.02)):
    # Ends and middle of the hand capsule, and the far end of the wrist capsule.
    spheres = (
      ("wrist", f"{side}_wrist_pitch_link", [0.06, 0, 0]),
      ("palm", f"{side}_wrist_yaw_link", [0.069, 0, 0]),
      ("knuckles", f"{side}_wrist_yaw_link", [0.11, y / 2, 0]),
      ("fingers", f"{side}_wrist_yaw_link", [0.151, y, 0]),
    )
    for part, link, pos in spheres:
      geom = f"{side}_{part}_solid"
      spec.body(link).add_geom(
        name=geom, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[HAND_RADIUS, 0, 0], pos=pos,
        **invisible,
      )
      for name, *_ in boxes:
        spec.add_pair(
          geomname1=geom, geomname2=f"board_{name}_solid", condim=3,
          friction=[0.6, 0.6, 0.005, 0.0001, 0.0001], solref=[0.006, 1.0],
        )


def make_spec(board: BoardCfg = BoardCfg()) -> mujoco.MjSpec:
  spec = get_spec()
  _add_board_mesh(spec, board)
  pos, mat = _board_in_left_foot(board)
  body = spec.body("left_ankle_roll_link").add_body(
    name=BOARD_BODY, pos=pos, quat=_quat(mat), mass=board.mass,
    ipos=[0, 0, 0.02], inertia=list(board.inertia), explicitinertial=True,
  )
  visual = dict(contype=0, conaffinity=0, group=2, density=0)
  body.add_geom(
    name="board_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="board",
    rgba=[0.95, 0.35, 0.1, 1], **visual,
  )
  for side in ("left", "right"):
    fpos, fmat = _foot_in_board(side, board)
    body.add_geom(
      name=f"{side}_binding", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.09, 0.045, 0.012],
      pos=fpos + fmat @ (SOLE + [0, 0, 0.002]), quat=_quat(fmat),
      rgba=[0.12, 0.12, 0.14, 1], **visual,
    )
  _add_board_contact(spec, body, board)
  rpos, rmat = _foot_in_board("right", board)
  eq = spec.add_equality(
    name="right_binding", type=mujoco.mjtEq.mjEQ_WELD,
    objtype=mujoco.mjtObj.mjOBJ_BODY, name1=BOARD_BODY, name2="right_ankle_roll_link",
    solref=[0.004, 1.0], solimp=[0.98, 0.999, 0.001, 0.5, 2.0],
  )
  data = np.zeros(11)
  data[3:6], data[6:10], data[10] = rpos, _quat(rmat), 0.2
  eq.data = data
  return spec


@lru_cache
def riding_stance(
  board: BoardCfg = BoardCfg(), knee: float = 0.9
) -> tuple[dict[str, float], tuple[float, ...], tuple[float, ...]]:
  """Solve a crouched pose with both feet in the bindings and the COM over the board.

  Returns joint positions and the pelvis pose (pos, wxyz quat) in the board frame.
  """
  model = make_spec(board).compile()
  data = mujoco.MjData(model)
  legs = [f"{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
  names = [f"left_{j}" for j in legs] + [f"right_{j}" for j in legs]
  adr = np.array([model.joint(n).qposadr[0] for n in names])
  lo, hi = np.array([model.joint(n).range for n in names]).T
  margin = 0.05 * (hi - lo)
  arms = {
    "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.6, "right_shoulder_roll_joint": -0.6,
    "left_elbow_joint": 0.9, "right_elbow_joint": 0.9,
    "waist_pitch_joint": 0.15,
  }
  for name, value in arms.items():
    data.qpos[model.joint(name).qposadr[0]] = value
  guess = np.array([-0.45, 0.1, 0.15, knee, -0.45, -0.1])
  guess = np.concatenate([guess, guess * [1, -1, -1, 1, 1, -1]])
  bid, rid = model.body(BOARD_BODY).id, model.body("right_ankle_roll_link").id
  rpos, rmat = _foot_in_board("right", board)

  def residual(q):
    data.qpos[adr] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    bmat, bpos = data.xmat[bid].reshape(3, 3), data.xpos[bid]
    pos_err = bmat.T @ (data.xpos[rid] - bpos) - rpos
    rot_err = (bmat.T @ data.xmat[rid].reshape(3, 3) - rmat).ravel()
    level = bmat[:, 2] - [0, 0, 1]
    com = bmat.T @ (data.subtree_com[0] - bpos)
    return np.concatenate(
      [50 * pos_err, 20 * rot_err, 20 * level, 10 * com[:2], [2 * (q[3] - knee)],
       0.02 * (q - guess)]
    )

  sol = least_squares(residual, np.clip(guess, lo + margin, hi - margin), bounds=(lo + margin, hi - margin))
  err = np.abs(residual(sol.x)[:15]).max() / 20
  if err > 5e-3:
    raise RuntimeError(f"No riding stance found for {board}: residual {err:.4f}")
  bmat, bpos = data.xmat[bid].reshape(3, 3), data.xpos[bid]
  joints = arms | {n: float(v) for n, v in zip(names, sol.x, strict=True)}
  return joints, tuple(bmat.T @ (data.qpos[:3] - bpos)), tuple(_quat(bmat.T))


def get_robot_cfg(board: BoardCfg = BoardCfg()) -> EntityCfg:
  joints, pos, quat = riding_stance(board)
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=pos, rot=quat, joint_pos=joints | {".*": 0.0}, joint_vel={".*": 0.0}
    ),
    collisions=(FULL_COLLISION,),
    spec_fn=lambda: make_spec(board),
    articulation=ARTICULATION,
  )
