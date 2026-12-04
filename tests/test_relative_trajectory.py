"""Default-relative EEF poses become world constraints before any IK search."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from supermimic.ik_gen.trajectory import (
  complete_trajectory,
  normalize_eef_trajectory,
)
from supermimic.omni_ik.search import resample_trajectory, search_trajectories


class AnchorRobot:
  eef_names = ["left", "right"]
  neutral = np.asarray([0.7])
  fingerprint = "two-default-eef-anchors"

  def fk(self, qpos):
    np.testing.assert_array_equal(qpos, self.neutral)
    half = np.sqrt(0.5)
    return np.asarray([
      [1, 2, 3, half, 0, 0, half],       # Left default: Rz(90).
      [-2, 4, 0.5, half, half, 0, 0],   # Right default: Rx(90).
    ])


class LinearRobot:
  eef_names = ["hand"]
  model = SimpleNamespace(nq=1, nv=1)
  neutral = np.asarray([1.0])
  active_dofs = np.asarray([0])
  fingerprint = "linear-default-one"
  config = {}

  def fk(self, qpos):
    return np.asarray([[qpos[0], 0, 0, 1, 0, 0, 0]])

  def difference(self, first, second):
    return np.asarray(second) - first

  def interpolate(self, first, second, alpha):
    return np.asarray(first) + alpha * self.difference(first, second)

  def valid(self, qpos):
    return bool(np.isfinite(qpos).all() and 0 <= qpos[0] <= 4), "joint_limit"

  def refine(self, seed, target, position_mask, orientation_mask, **kwargs):
    qpos = np.asarray(seed).copy()
    if position_mask[0]:
      qpos[0] = target[0, 0]
    return qpos, {"success": True}


class LinearLibrary:
  qpos = np.asarray([[0.5], [1], [2], [3]])

  def query(self, target, position_mask, orientation_mask, k=16):
    return np.arange(min(k, len(self.qpos)))


def relative_poses(names, translations):
  translations = np.asarray(translations, dtype=float)
  poses = np.zeros((*translations.shape[:-1], 7))
  poses[..., :3], poses[..., 3] = translations, 1
  return {
    "eef_names": np.asarray(names), "eef_poses": poses,
    "time_s": np.arange(len(poses), dtype=float),
  }


class RelativeNormalizationTests(unittest.TestCase):
  def assert_world_absolute(self, trajectory):
    for key, value in (
      ("coordinate_frame", "world"), ("pose_mode", "absolute"),
      ("quaternion_order", "wxyz"),
    ):
      self.assertEqual(str(np.asarray(trajectory[key]).item()), value)

  def test_zero_delta_recovers_each_default_pose(self):
    robot = AnchorRobot()
    source = relative_poses(robot.eef_names, np.zeros((2, 2, 3)))
    result = normalize_eef_trajectory(robot, source)
    self.assert_world_absolute(result)
    np.testing.assert_allclose(result["eef_poses"], np.repeat(robot.fk(robot.neutral)[None], 2, axis=0))

  def test_nonidentity_default_rotates_local_translation_and_right_composes_rotation(self):
    robot = AnchorRobot()
    source = relative_poses(["left"], [[[0.1, 0.2, 0.3]]])
    half = np.sqrt(0.5)
    source["eef_poses"][0, 0, 3:] = [half, half, 0, 0]
    source.update(pose_mode="relative", coordinate_frame="default_eef")
    result = normalize_eef_trajectory(robot, source)
    np.testing.assert_allclose(result["eef_poses"][0, 0, :3], [0.8, 2.1, 3.3])
    # Rz(90) @ Rx(90) has wxyz=(.5,.5,.5,.5); the reversed product differs.
    np.testing.assert_allclose(result["eef_poses"][0, 0, 3:], [0.5] * 4)

  def test_reversed_and_subset_names_keep_their_independent_tool_anchors(self):
    robot = AnchorRobot()
    source = relative_poses(["right", "left"], [[[0, 0.1, 0], [0.1, 0, 0]]])
    result = normalize_eef_trajectory(robot, source)
    np.testing.assert_array_equal(result["eef_names"], ["right", "left"])
    np.testing.assert_allclose(result["eef_poses"][0, :, :3], [[-2, 4, 0.6], [1, 2.1, 3]])
    np.testing.assert_allclose(result["eef_poses"][0, :, 3:], robot.fk(robot.neutral)[[1, 0], 3:])
    subset = normalize_eef_trajectory(robot, relative_poses(["right"], [[[0, 0.2, 0]]]))
    self.assertEqual(subset["eef_poses"].shape, (1, 1, 7))
    np.testing.assert_allclose(subset["eef_poses"][0, 0, :3], [-2, 4, 0.7])

  def test_frames_accumulate_from_the_default_pose(self):
    source = relative_poses(["left"], [[[0.1, 0, 0]], [[0.1, 0, 0]], [[0.2, 0, 0]]])
    result = normalize_eef_trajectory(AnchorRobot(), source)
    # Left default is Rz(90), so each local +x step advances world +y.
    np.testing.assert_allclose(result["eef_poses"][:, 0, :3], [[1, 2.1, 3], [1, 2.2, 3], [1, 2.4, 3]])

  def test_position_and_orientation_nan_blocks_are_independent(self):
    robot = AnchorRobot()
    source = relative_poses(["left"], [[[0.1, 0, 0]], [[0, 0, 0]]])
    source["eef_poses"][0, 0, 3:] = np.nan
    source["eef_poses"][1, 0, :3] = np.nan
    result = normalize_eef_trajectory(robot, source)
    np.testing.assert_allclose(result["eef_poses"][0, 0, :3], [1, 2.1, 3])
    self.assertTrue(np.isnan(result["eef_poses"][0, 0, 3:]).all())
    self.assertTrue(np.isnan(result["eef_poses"][1, 0, :3]).all())
    np.testing.assert_allclose(result["eef_poses"][1, 0, 3:], robot.fk(robot.neutral)[0, 3:])

  def test_legacy_world_is_absolute_idempotent_and_does_not_mutate_input(self):
    robot = AnchorRobot()
    source = relative_poses(["left"], [[[7, 8, 9]]])
    source["coordinate_frame"] = np.asarray("world")  # Old files omit pose_mode.
    original = source["eef_poses"].copy()
    result = normalize_eef_trajectory(robot, source)
    self.assert_world_absolute(result)
    np.testing.assert_array_equal(result["eef_poses"], original)
    repeated = normalize_eef_trajectory(robot, result)
    np.testing.assert_array_equal(repeated["eef_poses"], result["eef_poses"])
    np.testing.assert_array_equal(source["eef_poses"], original)
    self.assertNotIn("pose_mode", source)
    self.assertIsNot(result, source)
    result["eef_poses"][0, 0, 0] = 100
    np.testing.assert_array_equal(source["eef_poses"], original)

  def test_relative_normalization_does_not_mutate_source_or_apply_anchor_twice(self):
    source = relative_poses(["left"], [[[0.1, 0, 0]]])
    original = source["eef_poses"].copy()
    result = normalize_eef_trajectory(AnchorRobot(), source)
    repeated = normalize_eef_trajectory(AnchorRobot(), result)
    np.testing.assert_allclose(repeated["eef_poses"], result["eef_poses"], atol=1e-15)
    np.testing.assert_array_equal(source["eef_poses"], original)
    self.assertNotIn("coordinate_frame", source)

  def test_conflicting_modes_and_unknown_frames_are_rejected(self):
    source = relative_poses(["left"], [[[0, 0, 0]]])
    for mode, frame in (("relative", "world"), ("absolute", "default_eef")):
      with self.subTest(mode=mode, frame=frame):
        with self.assertRaisesRegex(ValueError, "requires coordinate_frame"):
          normalize_eef_trajectory(AnchorRobot(), dict(source, pose_mode=mode, coordinate_frame=frame))
    with self.assertRaisesRegex(ValueError, "coordinate_frame"):
      normalize_eef_trajectory(AnchorRobot(), dict(source, coordinate_frame="unknown"))

  def test_explicit_absolute_without_frame_is_valid_and_not_reanchored(self):
    source = relative_poses(["left"], [[[7, 8, 9]]])
    source["pose_mode"] = "absolute"
    result = normalize_eef_trajectory(AnchorRobot(), source)
    self.assert_world_absolute(result)
    np.testing.assert_array_equal(result["eef_poses"], source["eef_poses"])

  def test_boolean_masks_preserve_independent_unconstrained_pose_blocks(self):
    robot = AnchorRobot()
    source = relative_poses(["left"], [[[0.1, 0, 0]], [[0.2, 0, 0]]])
    source["position_constraint_mask"] = np.asarray([[True], [False]])
    source["orientation_constraint_mask"] = np.asarray([[False], [True]])
    original = source["eef_poses"].copy()
    result = normalize_eef_trajectory(robot, source)
    np.testing.assert_allclose(result["eef_poses"][0, 0, :3], [1, 2.1, 3])
    self.assertTrue(np.isnan(result["eef_poses"][0, 0, 3:]).all())
    self.assertTrue(np.isnan(result["eef_poses"][1, 0, :3]).all())
    np.testing.assert_allclose(result["eef_poses"][1, 0, 3:], robot.fk(robot.neutral)[0, 3:])
    for key in ("position_constraint_mask", "orientation_constraint_mask"):
      np.testing.assert_array_equal(result[key], source[key])
    np.testing.assert_array_equal(source["eef_poses"], original)


class RelativeSearchIntegrationTests(unittest.TestCase):
  def setUp(self):
    self.robot, self.library = LinearRobot(), LinearLibrary()

  def test_complete_consumes_default_relative_constraints(self):
    source = relative_poses(["hand"], [[[0, 0, 0]], [[0.2, 0, 0]]])
    result = complete_trajectory(self.robot, source, self.library)
    np.testing.assert_allclose(result["qpos"][:, 0], [1, 1.2])
    np.testing.assert_allclose(result["target_eef_poses"][:, 0, 0], [1, 1.2])

  def test_search_consumes_default_relative_constraints(self):
    source = relative_poses(["hand"], [[[0, 0, 0]], [[0.2, 0, 0]]])
    result = search_trajectories(self.robot, source, self.library, top_k=1)
    np.testing.assert_allclose(result["qpos"][0, :, 0], [1, 1.2])
    np.testing.assert_allclose(result["target_eef_poses"][:, 0, 0], [1, 1.2])

  def test_initial_qpos_does_not_replace_default_anchor_in_either_search(self):
    source = relative_poses(["hand"], [[[1, 0, 0]], [[1.1, 0, 0]]])
    initial = np.asarray([2.0])
    complete = complete_trajectory(self.robot, source, self.library, initial_qpos=initial)
    searched = search_trajectories(self.robot, source, self.library, top_k=1, initial_qpos=initial)
    np.testing.assert_allclose(complete["qpos"][:, 0], [2, 3.1])
    np.testing.assert_allclose(searched["qpos"][0, :, 0], [2, 3.1])
    # Zero relative pose is still world q=1 even when an incompatible initial q=2 is supplied.
    zero = relative_poses(["hand"], [[[0, 0, 0]]])
    with self.assertRaisesRegex(ValueError, "initial_qpos.*does not satisfy"):
      complete_trajectory(self.robot, zero, self.library, initial_qpos=initial)
    with self.assertRaisesRegex(ValueError, "initial_qpos.*does not satisfy"):
      search_trajectories(self.robot, zero, self.library, top_k=1, initial_qpos=initial)

  def test_resampled_world_targets_are_not_reanchored_during_search(self):
    source = relative_poses(["hand"], [[[0, 0, 0]], [[0.2, 0, 0]]])
    resampled = resample_trajectory(self.robot, source, fps=2)
    np.testing.assert_allclose(resampled["eef_poses"][:, 0, 0], [1, 1.1, 1.2])
    result = search_trajectories(self.robot, resampled, self.library, top_k=1)
    np.testing.assert_allclose(result["qpos"][0, :, 0], [1, 1.1, 1.2])


if __name__ == "__main__":
  unittest.main()
