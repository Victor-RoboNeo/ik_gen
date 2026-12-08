"""HDF5 relative poses become the NPZ layout consumed by omni_ik search."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from omnik.ik_gen.trajectory import load_trajectory, normalize_eef_trajectory
from omnik.ik_gen.trans import parse_keys, trans


class _Anchor:
  eef_names = ["left_wrist", "right_wrist"]
  neutral = np.zeros(1)

  def fk(self, qpos):
    del qpos
    return np.asarray(
      [
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
      ]
    )


class TransTests(unittest.TestCase):
  def test_parse_keys_accepts_a_bracket_list(self):
    self.assertEqual(
      parse_keys(["[left_pose, right_pose]"]),
      [("left_pose", "left_wrist"), ("right_pose", "right_wrist")],
    )

  def test_h5_directory_becomes_relative_search_npz(self):
    h5py = __import__("h5py")
    poses = np.asarray(
      [
        [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
      ]
    )
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      source = root / "in"
      source.mkdir()
      with h5py.File(source / "3.h5", "w") as handle:
        for name in ("left_pose", "right_pose"):
          dataset = handle.create_dataset(name, data=poses)
          dataset.attrs["columns"] = "x,y,z,qx,qy,qz,qw"
        handle.create_dataset("timestamp_ns", data=np.asarray([10, 40], dtype=np.int64))
      written, failures, skipped = trans(
        source, ["left_pose", "right_pose"], root / "out"
      )
      self.assertEqual(failures, [])
      self.assertEqual(skipped, [])
      self.assertEqual(written, [root / "out" / "3.npz"])
      loaded = load_trajectory(written[0])
      np.testing.assert_array_equal(
        loaded["eef_names"], ["left_wrist", "right_wrist"]
      )
      # Handle +x maps to tool -x.
      np.testing.assert_allclose(
        loaded["eef_poses"][:, 0, :3], [[-0.01, 0.0, 0.0], [-0.02, 0.0, 0.0]]
      )
      np.testing.assert_allclose(loaded["eef_poses"][:, 0, 3:], [[1, 0, 0, 0], [1, 0, 0, 0]])
      np.testing.assert_allclose(loaded["time_s"], [0.0, 30e-9])
      self.assertEqual(str(loaded["pose_mode"]), "relative")
      self.assertEqual(str(loaded["coordinate_frame"]), "default_eef")
      canonical = normalize_eef_trajectory(_Anchor(), loaded)
      self.assertEqual(str(canonical["pose_mode"]), "absolute")
      np.testing.assert_allclose(canonical["eef_poses"][1, 1, :3], [0.97, 0.0, 0.0])

  def test_handle_axes_map_into_the_tool_frame(self):
    h5py = __import__("h5py")
    # Columns are x,y,z,qx,qy,qz,qw. Rows are +x, +y, +z and a +90° rotation about z.
    half = np.sqrt(0.5)
    poses = np.asarray(
      [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, half, half],
      ]
    )
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      with h5py.File(root / "1.h5", "w") as handle:
        dataset = handle.create_dataset("right_pose", data=poses)
        dataset.attrs["columns"] = "x,y,z,qx,qy,qz,qw"
        handle.create_dataset(
          "timestamp_ns", data=np.arange(len(poses), dtype=np.int64)
        )
      written, failures, skipped = trans(
        root / "1.h5", ["right_pose"], root / "1.npz"
      )
      self.assertEqual(failures, [])
      self.assertEqual(skipped, [])
      loaded = load_trajectory(written[0])
      np.testing.assert_allclose(
        loaded["eef_poses"][:, 0, :3],
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
      )
      np.testing.assert_allclose(
        loaded["eef_poses"][3, 0, 3:], [half, 0.0, half, 0.0], atol=1e-12
      )

  def test_bad_timestamp_is_reported_and_other_files_continue(self):
    h5py = __import__("h5py")
    pose = np.asarray([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      source = root / "in"
      source.mkdir()
      for name, stamps in (("1", [10]), ("2", [30, 20])):
        with h5py.File(source / f"{name}.h5", "w") as handle:
          for key in ("left_pose", "right_pose"):
            dataset = handle.create_dataset(key, data=np.repeat(pose, len(stamps), axis=0))
            dataset.attrs["columns"] = "x,y,z,qx,qy,qz,qw"
          handle.create_dataset("timestamp_ns", data=np.asarray(stamps, dtype=np.int64))
      written, failures, skipped = trans(
        source, ["left_pose", "right_pose"], root / "out"
      )
      self.assertEqual([path.name for path in written], ["1.npz"])
      self.assertEqual(skipped, [])
      self.assertEqual(len(failures), 1)
      self.assertTrue(str(failures[0]["input"]).endswith("2.h5"))
      self.assertEqual(failures[0]["error"], "timestamp_ns must be strictly increasing")
      written_again, failures_again, skipped_again = trans(
        source, ["left_pose", "right_pose"], root / "out"
      )
      self.assertEqual(written_again, [])
      self.assertEqual([path.name for path in skipped_again], ["1.npz"])
      self.assertEqual(failures_again[0]["error"], failures[0]["error"])
