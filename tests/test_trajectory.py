"""Graph/format validation with a two-branch kinematic robot, without a renderer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from supermimic.ik_gen.trajectory import complete_trajectory, load_trajectory


class BranchRobot:
  eef_names = ["hand", "chest"]
  model = SimpleNamespace(nq=1, nv=1)
  neutral = np.array([1.0])
  active_dofs = np.array([0])
  fingerprint = "branch-robot"
  manifest = {}

  def __init__(self, *, negative_only_at_two=False, collision=False):
    self.negative_only_at_two = negative_only_at_two
    self.collision = collision

  def difference(self, first, second):
    return np.asarray(second) - first

  def interpolate(self, first, second, alpha):
    return first + alpha * self.difference(first, second)

  def fk(self, q):
    return np.array([[abs(q[0]), 0, 0, 1, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0.0]])

  def valid(self, q):
    if not np.isfinite(q).all() or np.any(np.abs(q) > 4):
      return False, "joint_limit"
    if self.collision and 0.4 < q[0] < 0.6:
      return False, "collision"
    return True, "ok"

  def refine(self, seed, target, pmask, omask, **kwargs):
    q = np.asarray(seed).copy()
    if pmask[0]:
      desired = target[0, 0]
      if desired < 0 or abs(desired) > 4:
        return q, {"success": False, "reason": "unreachable"}
      sign = -1 if q[0] < 0 else 1
      if self.negative_only_at_two and desired >= 2 and sign > 0:
        return q, {"success": False, "reason": "branch_unavailable"}
      q[0] = sign * desired
    return q, {"success": True}


class BranchLibrary:
  qpos = np.array([[1.0], [-1.0], [2.0], [-2.0]])

  def query(self, target, pmask, omask, k=16):
    return np.arange(min(k, len(self.qpos)))


def wrist_path(values, *, time_s=None, quaternion_sign=1):
  poses = np.zeros((len(values), 1, 7))
  poses[:, 0, 0], poses[:, 0, 3] = values, quaternion_sign
  return dict(
    eef_names=np.array(["hand"]),
    eef_poses=poses,
    time_s=np.arange(len(values), dtype=float) if time_s is None else time_s,
    coordinate_frame=np.asarray("world"),
    pose_mode=np.asarray("absolute"),
  )


class TrajectoryTests(unittest.TestCase):
  def test_global_branch_survives_future_velocity_constraint(self):
    robot = BranchRobot(negative_only_at_two=True)
    result = complete_trajectory(
      robot,
      wrist_path([1, 2]),
      BranchLibrary(),
      max_velocity=1.5,
      candidates=2,
      retrieval_count=4,
    )
    # A greedy nearest-neutral choice +1 cannot reach the only final solution -2.
    np.testing.assert_allclose(result["qpos"][:, 0], [-1, -2])
    np.testing.assert_allclose(result["eef_poses"][:, 0, 0], [1, 2])
    np.testing.assert_allclose(result["eef_poses"][:, 1, 2], 1)
    self.assertTrue(np.isnan(result["position_error_m"][:, 1]).all())

  def test_joint_path_is_preserved_and_time_controls_velocity(self):
    robot = BranchRobot()
    trajectory = dict(
      qpos=np.array([[0.0], [1.0], [2.0]]), time_s=np.array([0, 0.5, 2])
    )
    with self.assertRaisesRegex(ValueError, "velocity_limit"):
      complete_trajectory(robot, trajectory, max_velocity=1)
    result = complete_trajectory(robot, trajectory, max_velocity=2.01)
    np.testing.assert_array_equal(result["qpos"], trajectory["qpos"])
    np.testing.assert_allclose(result["qvel"][:, 0], [2, 2, 2 / 3])

  def test_configured_limits_are_used_and_explicit_limits_override(self):
    robot = BranchRobot()
    robot.config = {"velocity_limits": 0.5, "acceleration_limits": 0.1}
    trajectory = dict(qpos=np.array([[0.0], [1.0], [2.0]]), fps=1)
    with self.assertRaisesRegex(ValueError, "velocity_limit"):
      complete_trajectory(robot, trajectory)
    complete_trajectory(robot, trajectory, max_velocity=1.1)
    trajectory["qpos"][2, 0] = 2.5
    with self.assertRaisesRegex(ValueError, "Acceleration limit exceeded"):
      complete_trajectory(robot, trajectory, max_velocity=2)
    complete_trajectory(robot, trajectory, max_velocity=2, max_acceleration=1)

  def test_joint_only_input_must_use_supported_conventions(self):
    with self.assertRaisesRegex(ValueError, "coordinate_frame"):
      complete_trajectory(
        BranchRobot(), dict(qpos=np.array([[0.0]]), fps=1, coordinate_frame="local")
      )

  def test_quaternion_sign_does_not_change_solution(self):
    first = complete_trajectory(BranchRobot(), wrist_path([1, 1.1]), BranchLibrary())
    second = complete_trajectory(
      BranchRobot(), wrist_path([1, 1.1], quaternion_sign=-1), BranchLibrary()
    )
    np.testing.assert_array_equal(first["qpos"], second["qpos"])
    np.testing.assert_allclose(first["orientation_error_rad"][:, 0], 0)
    np.testing.assert_allclose(second["orientation_error_rad"][:, 0], 0)

  def test_partial_nan_block_is_rejected(self):
    trajectory = wrist_path([1])
    trajectory["eef_poses"][0, 0, 1] = np.nan
    with self.assertRaisesRegex(ValueError, "all finite or all NaN"):
      complete_trajectory(BranchRobot(), trajectory, BranchLibrary())

  def test_position_only_constraint_and_single_frame(self):
    trajectory = wrist_path([1])
    trajectory["eef_poses"][..., 3:] = np.nan
    result = complete_trajectory(BranchRobot(), trajectory, BranchLibrary())
    np.testing.assert_array_equal(result["qvel"], [[0]])
    np.testing.assert_array_equal(result["qacc"], [[0]])
    self.assertFalse(result["orientation_constraint_mask"].any())
    self.assertTrue(np.isfinite(result["eef_poses"]).all())

  def test_empty_constraint_frame_is_rejected(self):
    trajectory = wrist_path([1])
    trajectory["eef_poses"][:] = np.nan
    with self.assertRaisesRegex(ValueError, "no finite constraint"):
      complete_trajectory(BranchRobot(), trajectory, BranchLibrary())

  def test_unreachable_target_is_not_nearest_neighbor_success(self):
    with self.assertRaisesRegex(ValueError, "No feasible IK candidate at frame 0"):
      complete_trajectory(BranchRobot(), wrist_path([-1]), BranchLibrary())

  def test_interpolation_collision_is_checked(self):
    with self.assertRaisesRegex(ValueError, "interpolated_collision"):
      complete_trajectory(
        BranchRobot(collision=True), dict(qpos=np.array([[0.0], [1.0]]), fps=1)
      )

  def test_acceleration_failure_is_explicit(self):
    with self.assertRaisesRegex(ValueError, "Acceleration limit exceeded"):
      complete_trajectory(
        BranchRobot(),
        wrist_path([1, 1.2, 1.9]),
        BranchLibrary(),
        max_velocity=0.8,
        max_acceleration=0.2,
        initial_qpos=np.array([1.0]),
      )

  def test_initial_configuration_is_a_hard_first_frame_anchor(self):
    result = complete_trajectory(
      BranchRobot(),
      wrist_path([1, 1.1]),
      BranchLibrary(),
      initial_qpos=np.array([-1.0]),
    )
    np.testing.assert_array_equal(result["qpos"][0], [-1])
    with self.assertRaisesRegex(ValueError, "add a timed transition"):
      complete_trajectory(
        BranchRobot(), wrist_path([1]), BranchLibrary(), initial_qpos=np.array([0.5])
      )

  def test_non_increasing_time_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "strictly increasing"):
      complete_trajectory(
        BranchRobot(), wrist_path([1, 1.1], time_s=[0, 0]), BranchLibrary()
      )

  def test_unknown_or_duplicate_eef_names_are_rejected(self):
    trajectory = wrist_path([1])
    trajectory["eef_names"] = np.array(["unknown"])
    with self.assertRaisesRegex(ValueError, "Unknown EEF"):
      complete_trajectory(BranchRobot(), trajectory, BranchLibrary())

  def test_multi_clip_directory_requires_selection(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      np.save(root / "joint_pos.npy", np.arange(4)[:, None])
      np.save(root / "motion_ends.npy", np.array([2, 4]))
      (root / "joint_names.json").write_text(json.dumps(["joint"]))
      (root / "metadata.json").write_text(json.dumps({"fps": 50}))
      with self.assertRaisesRegex(ValueError, "multiple motion clips"):
        load_trajectory(root)
      result = load_trajectory(root, clip=1)
      np.testing.assert_array_equal(result["joint_pos"][:, 0], [2, 3])
      self.assertEqual(float(result["fps"]), 50)

  def test_npz_roundtrip_has_no_pickle(self):
    result = complete_trajectory(BranchRobot(), wrist_path([1]), BranchLibrary())
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "trajectory.npz"
      np.savez_compressed(path, **result)
      loaded = load_trajectory(path)
      self.assertEqual(
        json.loads(str(loaded["metadata_json"]))["mode"], "candidate_graph_ik"
      )

  def test_output_includes_named_scalar_joints_and_floating_root(self):
    robot = BranchRobot()
    robot.scalar = {"wrist": (2, 8, 7), "elbow": (1, 7, 6)}
    robot.free_joint = 0
    robot.model = SimpleNamespace(nq=9, nv=8, jnt_qposadr=np.array([0, 7, 8]))
    qpos = np.array([[0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 0.7, 0.8]])
    result = complete_trajectory(robot, dict(qpos=qpos, fps=30))
    np.testing.assert_array_equal(result["joint_names"], ["wrist", "elbow"])
    np.testing.assert_array_equal(result["joint_pos"], [[0.8, 0.7]])
    np.testing.assert_array_equal(result["root_pos_w"], qpos[:, :3])
    np.testing.assert_array_equal(result["root_quat_w"], qpos[:, 3:7])
    self.assertEqual(str(result["coordinate_frame"]), "world")
    self.assertEqual(str(result["quaternion_order"]), "wxyz")

  def test_output_without_scalar_map_preserves_mock_compatibility(self):
    result = complete_trajectory(BranchRobot(), dict(qpos=np.array([[0.0]]), fps=1))
    self.assertNotIn("joint_names", result)
    self.assertNotIn("root_pos_w", result)


if __name__ == "__main__":
  unittest.main()
