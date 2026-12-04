"""Real MuJoCo checks for FK/Jacobians, floating roots and constrained IK."""

import json
from pathlib import Path

import numpy as np
import pytest

from supermimic.ik_gen.kinematics import RobotModel, pose_error

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_fingerprint_and_fk_are_repeatable():
  first = RobotModel(EXAMPLES / "dual_arm.json")
  second = RobotModel(EXAMPLES / "dual_arm.json")
  assert first.fingerprint == second.fingerprint
  assert len(first.scalar) == 7
  assert len(first.active_names) == 7
  np.testing.assert_allclose(first.fk(first.neutral), second.fk(second.neutral))


def test_world_jacobian_matches_manifold_finite_difference():
  robot = RobotModel(EXAMPLES / "dual_arm.json")
  q = robot.neutral.copy()
  jac = robot.jacobian(q)
  baseline = robot.fk(q)
  for dof in robot.active_dofs:
    step = np.zeros(robot.model.nv)
    step[dof] = 1e-6
    import mujoco

    perturbed = q.copy()
    mujoco.mj_integratePos(robot.model, perturbed, step, 1.0)
    dp, dr = pose_error(baseline, robot.fk(perturbed))
    np.testing.assert_allclose(jac[:, :, dof], np.c_[dp, dr] / 1e-6, atol=2e-6)


def test_refine_roundtrip_with_locked_joint():
  cfg = json.loads((EXAMPLES / "dual_arm.json").read_text())
  cfg["active_joints"].remove("waist_yaw")
  cfg["locked_joints"] = {"waist_yaw": 0.0}
  robot = RobotModel(cfg, base_dir=EXAMPLES)
  target_q = robot.neutral.copy()
  target_q[robot.active_qpos] += 0.04
  target = robot.fk(target_q)
  mask = np.array([True, True, False])
  q, info = robot.refine(
    robot.neutral,
    target,
    mask,
    mask,
    position_tolerance=1e-5,
    orientation_tolerance=1e-4,
  )
  assert info["success"], info
  assert q[robot.scalar["waist_yaw"][1]] == 0.0
  wrong = q.copy()
  wrong[robot.scalar["waist_yaw"][1]] = 0.1
  assert robot.valid(wrong) == (False, "locked_joint_or_sampling_bound")


def test_free_root_uses_tangent_dimension_and_planar_bounds(tmp_path):
  xml = tmp_path / "robot.xml"
  xml.write_text("""<mujoco><worldbody><body name="base" pos="0 0 1">
  <freejoint name="root"/><geom type="sphere" size=".05"/>
  <body name="arm"><joint name="elbow" range="-90 90"/>
  <geom type="capsule" size=".02" fromto="0 0 0 .4 0 0"/>
  <site name="tcp" pos=".4 0 0"/></body></body></worldbody></mujoco>""")
  robot = RobotModel(
    {
      "model_path": str(xml),
      "end_effectors": {"hand": "tcp"},
      "free_base": {
        "joint": "root",
        "position_lower": [-1, -1, 1],
        "position_upper": [1, 1, 1],
        "yaw_range": [-1, 1],
      },
      "collision_check": False,
    }
  )
  assert robot.model.nq == 8 and robot.model.nv == 7
  assert list(robot.scalar) == ["elbow"]
  assert robot.sample_dimension == 4
  q = robot.sample(np.full((1, robot.sample_dimension), 0.6))[0]
  assert robot.valid(q)[0]
  delta = robot.difference(robot.neutral, q)
  assert delta.shape == (7,)
  halfway = robot.interpolate(robot.neutral, q, 0.5)
  assert robot.valid(halfway)[0]
  np.testing.assert_allclose(robot.difference(robot.neutral, halfway), delta / 2)
  target = robot.fk(q)
  result, info = robot.refine(
    robot.neutral,
    target,
    [True],
    [True],
    position_tolerance=1e-5,
    orientation_tolerance=1e-4,
  )
  assert info["success"], info
  assert robot.valid(result)[0]
  assert result[2] == 1.0


def test_joint_name_mismatch_and_inactive_input_are_rejected():
  robot = RobotModel(EXAMPLES / "dual_arm.json")
  with pytest.raises(ValueError, match="match the model exactly"):
    robot.qpos_from_joints(np.zeros((2, 1)), ["unrelated_robot_joint"])


def test_pose_error_is_quaternion_sign_invariant():
  robot = RobotModel(EXAMPLES / "dual_arm.json")
  pose = robot.fk(robot.neutral)
  flipped = pose.copy()
  flipped[:, 3:] *= -1
  dp, dr = pose_error(pose, flipped)
  np.testing.assert_allclose(dp, 0, atol=1e-14)
  np.testing.assert_allclose(dr, 0, atol=1e-14)


def test_refine_rejects_nonfinite_constraints_and_tolerance():
  robot = RobotModel(EXAMPLES / "dual_arm.json")
  target = robot.fk(robot.neutral)
  with pytest.raises(ValueError, match="tolerances"):
    robot.refine(
      robot.neutral, target, [True] * 3, [True] * 3, position_tolerance=np.nan
    )
  target[0, 0] = np.nan
  with pytest.raises(ValueError, match="finite"):
    robot.refine(robot.neutral, target, [True] * 3, [True] * 3)
