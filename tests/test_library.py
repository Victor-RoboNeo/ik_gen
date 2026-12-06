"""Finite atlas contract tests; they do not need a robot asset or MuJoCo."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_SOURCE = Path(__file__).resolve().parents[1] / "library.py"
_SPEC = importlib.util.spec_from_file_location("ik_gen_test_library", _SOURCE)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
ConfigurationLibrary = _MODULE.ConfigurationLibrary
build_library = _MODULE.build_library


class ToyRobot:
  def __init__(self, fingerprint="toy-v1"):
    self.model = SimpleNamespace(nq=2, nv=2)
    self.eef_names = ["left", "right"]
    self.neutral = np.zeros(2)
    self.active_dofs = np.array([0, 1])
    self.sample_dimension = 2
    self.fingerprint = fingerprint
    self.manifest = {"sampling_bounds": {"q0": [-1, 1], "q1": [-1, 1]}}

  def sample(self, unit):
    return np.asarray(unit) * 2 - 1

  def fk(self, q):
    return np.array(
      [
        [q[0], q[1], 0, 1, 0, 0, 0],
        [-q[0], 0, q[1], np.cos(q[1] / 2), 0, 0, np.sin(q[1] / 2)],
      ]
    )

  def valid(self, q):
    return (False, "toy_collision") if q.sum() > 1.4 else (True, "")

  def difference(self, q0, q1):
    return q1 - q0


@unittest.skipUnless(
  importlib.util.find_spec("scipy"), "SciPy is required for Sobol sampling and KD trees"
)
class LibraryTests(unittest.TestCase):
  def setUp(self):
    self.directory = tempfile.TemporaryDirectory()
    self.addCleanup(self.directory.cleanup)
    self.path = Path(self.directory.name) / "library.npz"
    self.robot = ToyRobot()

  def build(self, **kwargs):
    defaults = dict(samples=24, seed=7, max_attempts=96, voxel_size=0.1)
    defaults.update(kwargs)
    return build_library(self.robot, self.path, **defaults)

  def test_roundtrip_joint_query_and_statistics(self):
    metadata = self.build()
    library = ConfigurationLibrary.load(self.path, self.robot)
    self.assertEqual(metadata["kept"], 24)
    self.assertEqual(
      metadata["attempted"], metadata["kept"] + sum(metadata["rejected"].values())
    )
    self.assertTrue(metadata["target_reached"])
    self.assertEqual(
      metadata["sampling_bounds"], self.robot.manifest["sampling_bounds"]
    )
    self.assertEqual(set(metadata["per_eef_occupied_cells"]), {"left", "right"})
    rows = library.query(library.poses[5], [True, True], [True, True], k=4)
    self.assertEqual(rows[0], 5)
    self.assertEqual(len(rows), 4)
    np.testing.assert_allclose(library.poses[5], self.robot.fk(library.qpos[5]))

  def test_quaternion_sign_does_not_change_query(self):
    self.build()
    library = ConfigurationLibrary.load(self.path, self.robot)
    target = library.poses[9].copy()
    first = library.query(target, [True, True], [True, True], k=8)
    target[:, 3:] *= -1
    second = library.query(target, [True, True], [True, True], k=8)
    np.testing.assert_array_equal(first, second)

  def test_unknown_components_and_bounded_mask_cache(self):
    self.build()
    library = ConfigurationLibrary.load(self.path, self.robot, max_cached_indices=2)
    for position, orientation in [
      ([1, 0], [0, 0]),
      ([0, 1], [0, 0]),
      ([0, 0], [1, 0]),
      ([1, 1], [0, 0]),
    ]:
      target = library.poses[4].copy()
      target[~np.asarray(position, dtype=bool), :3] = np.nan
      target[~np.asarray(orientation, dtype=bool), 3:] = np.nan
      result = library.query(target, position, orientation, k=1)
      self.assertEqual(len(result), 1)
      self.assertLessEqual(len(library._index_cache), 2)
    with self.assertRaises(ValueError):
      library.query(library.poses[0], [0, 0], [0, 0])

  def test_fingerprint_mismatch_is_loaded(self):
    self.build()
    library = ConfigurationLibrary.load(self.path, ToyRobot("another-model"))
    self.assertEqual(library.metadata["model_fingerprint"], "toy-v1")

  def test_nonunit_or_nonfinite_library_rejected(self):
    self.build()
    library = ConfigurationLibrary.load(self.path, self.robot)
    for quaternion in ([0, 0, 0, 0], [2, 0, 0, 0], [np.nan, 0, 0, 0]):
      poses = library.poses.copy()
      poses[0, 0, 3:] = quaternion
      with self.assertRaises(ValueError):
        ConfigurationLibrary(self.robot, library.qpos, poses, library.metadata)

  def test_budget_exhaustion_is_explicit_and_counts_rejections(self):
    metadata = self.build(samples=50, max_attempts=9, voxel_size=100, max_per_cell=1)
    self.assertFalse(metadata["target_reached"])
    self.assertEqual(metadata["stop_reason"], "max_attempts_reached")
    self.assertEqual(metadata["attempted"], 9)
    self.assertEqual(
      metadata["attempted"], metadata["kept"] + sum(metadata["rejected"].values())
    )
    self.assertLess(metadata["kept"], 50)

  def test_no_accepted_configuration_writes_no_output(self):
    self.robot.valid = lambda q: (False, "all_rejected")
    with self.assertRaisesRegex(RuntimeError, "No valid configurations"):
      self.build(max_attempts=4)
    self.assertFalse(self.path.exists())

  def test_overwrite_requires_explicit_force(self):
    self.build()
    original = self.path.read_bytes()
    with self.assertRaises(FileExistsError):
      self.build(seed=8)
    self.assertEqual(self.path.read_bytes(), original)
    self.build(seed=8, force=True)
    self.assertNotEqual(self.path.read_bytes(), original)

  def test_corrupt_convention_metadata_rejected(self):
    metadata = self.build()
    library = ConfigurationLibrary.load(self.path, self.robot)
    metadata["quaternion_order"] = "xyzw"
    with self.path.open("wb") as stream:
      np.savez(
        stream,
        qpos=library.qpos,
        eef_poses=library.poses,
        metadata_json=np.array(json.dumps(metadata)),
      )
    with self.assertRaisesRegex(ValueError, "quaternion_order"):
      ConfigurationLibrary.load(self.path, self.robot)


if __name__ == "__main__":
  unittest.main()
