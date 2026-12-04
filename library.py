"""Finite, model-bound configuration libraries and masked multi-EEF queries.

All stored poses are world-frame ``[x, y, z, qw, qx, qy, qz]``. Occupied
position voxels measure the sampled coverage; they do not certify coverage of
the continuous reachable workspace or the dynamic safety of a trajectory.
"""

import json
import math
import os
import tempfile
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FORMAT = "supermimic-configuration-library-v1"
_QUAT_TOL = 1e-4


def _json_value(value):
  if isinstance(value, dict):
    return {str(key): _json_value(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [_json_value(item) for item in value]
  if isinstance(value, np.ndarray):
    return value.tolist()
  if isinstance(value, np.generic):
    return value.item()
  if isinstance(value, Path):
    return str(value)
  return value


def _rotation_embedding(quaternions):
  """Flatten rotation matrices, so equivalent q and -q embed identically."""
  q = np.asarray(quaternions, dtype=np.float64)
  q = q / np.linalg.norm(q, axis=-1, keepdims=True)
  w, x, y, z = np.moveaxis(q, -1, 0)
  return np.stack(
    (
      1 - 2 * (y * y + z * z),
      2 * (x * y - z * w),
      2 * (x * z + y * w),
      2 * (x * y + z * w),
      1 - 2 * (x * x + z * z),
      2 * (y * z - x * w),
      2 * (x * z - y * w),
      2 * (y * z + x * w),
      1 - 2 * (x * x + y * y),
    ),
    axis=-1,
  )


def _pose_error(poses, eef_count):
  if poses.shape[-2:] != (eef_count, 7):
    return "invalid_eef_pose_shape"
  if not np.isfinite(poses).all():
    return "nonfinite_eef_pose"
  if np.any(np.abs(np.linalg.norm(poses[..., 3:], axis=-1) - 1) > _QUAT_TOL):
    return "nonunit_eef_quaternion"
  return None


class ConfigurationLibrary:
  """A finite joint configuration atlas bound to one robot specification.

  The search metric combines position in metres and rotation-matrix chordal
  distance. ``orientation_scale_m`` sets the approximate metres-per-radian
  weight for small angular differences. Results are IK seeds, not certified
  target solutions. At most four masked KD trees are retained by default.
  """

  def __init__(self, robot, qpos, poses, metadata, *, max_cached_indices=4):
    self.robot = robot
    self.qpos = np.asarray(qpos, dtype=np.float64)
    self.poses = np.asarray(poses, dtype=np.float64)
    self.metadata = _json_value(dict(metadata))
    if self.qpos.ndim != 2 or self.qpos.shape[1] != robot.model.nq:
      raise ValueError("Library qpos must have shape (samples, robot.model.nq)")
    if not len(self.qpos) or not np.isfinite(self.qpos).all():
      raise ValueError("Library qpos must be nonempty and finite")
    expected = (len(self.qpos), len(robot.eef_names), 7)
    if self.poses.shape != expected:
      raise ValueError(f"Library eef_poses must have shape {expected}")
    error = _pose_error(self.poses, len(robot.eef_names))
    if error:
      raise ValueError(f"Invalid library poses: {error}")
    defaults = dict(
      format=FORMAT,
      model_fingerprint=robot.fingerprint,
      eef_names=list(robot.eef_names),
      quaternion_order="wxyz",
    )
    for name, value in defaults.items():
      if name in self.metadata and self.metadata[name] != value:
        raise ValueError(f"Library {name} does not match the robot or format")
      self.metadata[name] = value
    if (
      isinstance(max_cached_indices, bool)
      or int(max_cached_indices) != max_cached_indices
      or max_cached_indices < 1
    ):
      raise ValueError("max_cached_indices must be a positive integer")
    self.max_cached_indices = int(max_cached_indices)
    self.orientation_scale_m = float(self.metadata.get("orientation_scale_m", 0.1))
    if not np.isfinite(self.orientation_scale_m) or self.orientation_scale_m <= 0:
      raise ValueError("orientation_scale_m must be finite and positive")
    self._index_cache = OrderedDict()
    # Arrays are immutable because cached trees must stay consistent with them.
    self.qpos = np.array(self.qpos, dtype=np.float64, order="C", copy=True)
    self.poses = np.array(self.poses, dtype=np.float64, order="C", copy=True)
    self.eef_poses = self.poses
    self.qpos.setflags(write=False)
    self.poses.setflags(write=False)

  @classmethod
  def load(cls, path, robot, *, max_cached_indices=4):
    with np.load(Path(path).expanduser(), allow_pickle=False) as saved:
      required = {"qpos", "eef_poses", "metadata_json"}
      if not required.issubset(saved.files):
        raise ValueError(
          f"Library is missing fields: {sorted(required - set(saved.files))}"
        )
      raw = saved["metadata_json"]
      if raw.shape != () or raw.dtype.kind not in "US":
        raise ValueError("metadata_json must be a scalar JSON string")
      text = raw.item()
      if isinstance(text, bytes):
        text = text.decode("utf-8")
      metadata = json.loads(text)
      if not isinstance(metadata, dict):
        raise ValueError("Library metadata must be a JSON object")
      required_metadata = {
        "format",
        "model_fingerprint",
        "eef_names",
        "quaternion_order",
      }
      if not required_metadata.issubset(metadata):
        raise ValueError("Library metadata lacks model, EEF, or convention identity")
      return cls(
        robot,
        saved["qpos"],
        saved["eef_poses"],
        metadata,
        max_cached_indices=max_cached_indices,
      )

  def _features(self, poses, position_mask, orientation_mask):
    blocks = []
    if position_mask.any():
      positions = poses[..., position_mask, :3]
      blocks.append(positions.reshape(positions.shape[:-2] + (-1,)))
    if orientation_mask.any():
      rotation = _rotation_embedding(poses[..., orientation_mask, 3:])
      blocks.append(
        rotation.reshape(rotation.shape[:-2] + (-1,))
        * (self.orientation_scale_m / math.sqrt(2))
      )
    return np.ascontiguousarray(np.concatenate(blocks, axis=-1), dtype=np.float64)

  def query(self, target, position_mask, orientation_mask, k=16):
    """Return joint candidate row indices for all constrained EEFs jointly.

    Unconstrained pose components may be NaN. Constrained query quaternions
    must be finite and nonzero; their magnitude is normalized for retrieval.
    Every mask must contain exactly one boolean per EEF.
    """
    count = len(self.robot.eef_names)
    target = np.asarray(target, dtype=np.float64)
    if target.shape != (count, 7):
      raise ValueError(f"target must have shape ({count}, 7)")
    masks = []
    for name, values in (
      ("position_mask", position_mask),
      ("orientation_mask", orientation_mask),
    ):
      raw = np.asarray(values)
      if raw.shape != (count,) or not np.isin(raw, [False, True]).all():
        raise ValueError(f"{name} must contain {count} booleans")
      masks.append(raw.astype(bool))
    position_mask, orientation_mask = masks
    if not (position_mask.any() or orientation_mask.any()):
      raise ValueError("At least one EEF position or orientation must be constrained")
    if not np.isfinite(target[position_mask, :3]).all():
      raise ValueError("Constrained EEF positions must be finite")
    q = target[orientation_mask, 3:]
    norms = np.linalg.norm(q, axis=-1)
    if (
      not np.isfinite(q).all() or not np.isfinite(norms).all() or np.any(norms < 1e-12)
    ):
      raise ValueError("Constrained EEF quaternions must be finite and nonzero")
    if isinstance(k, bool) or int(k) != k or k < 1:
      raise ValueError("k must be a positive integer")
    key = (position_mask.tobytes(), orientation_mask.tobytes())
    if key not in self._index_cache:
      from scipy.spatial import cKDTree

      features = self._features(self.poses, position_mask, orientation_mask)
      self._index_cache[key] = cKDTree(features)
      while len(self._index_cache) > self.max_cached_indices:
        self._index_cache.popitem(last=False)
    tree = self._index_cache.pop(key)
    self._index_cache[key] = tree
    distance, rows = tree.query(
      self._features(target, position_mask, orientation_mask),
      k=min(int(k), len(self.qpos)),
    )
    distance, rows = np.atleast_1d(distance), np.atleast_1d(rows).astype(np.int64)
    return rows[np.lexsort((rows, distance))]


def _atomic_save(output, qpos, poses, metadata, force):
  output = Path(output).expanduser()
  output.parent.mkdir(parents=True, exist_ok=True)
  if output.exists() and not force:
    raise FileExistsError(f"Refusing to overwrite library: {output}")
  temporary = None
  try:
    with tempfile.NamedTemporaryFile(
      mode="wb",
      dir=output.parent,
      prefix=f".{output.name}.",
      suffix=".pending",
      delete=False,
    ) as stream:
      temporary = Path(stream.name)
      np.savez_compressed(
        stream,
        qpos=qpos,
        eef_poses=poses,
        metadata_json=np.array(json.dumps(metadata, allow_nan=False, sort_keys=True)),
      )
      stream.flush()
      os.fsync(stream.fileno())
    if force:
      os.replace(temporary, output)
    else:
      # A hard link publishes atomically without replacing a concurrently
      # created output. Both files are on the same filesystem.
      os.link(temporary, output)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)


def build_library(
  robot,
  output,
  *,
  samples=200000,
  seed=0,
  max_attempts=None,
  voxel_size=0.05,
  max_per_cell=8,
  min_joint_distance=0.05,
  progress=None,
  force=False,
):
  """Build a Sobol-sampled finite atlas and return its persisted metadata.

  ``samples`` is the requested *retained* configuration count. Sampling stops
  at that count or ``max_attempts`` evaluated configurations. The default
  budget is twenty attempts per requested configuration. A nonempty partial
  library is saved with ``target_reached=False`` and an explicit stop reason;
  no accepted configurations raises RuntimeError and writes no library.
  """
  from scipy.stats import qmc

  for name, value in (("samples", samples), ("max_per_cell", max_per_cell)):
    if isinstance(value, bool) or int(value) != value or value < 1:
      raise ValueError(f"{name} must be a positive integer")
  samples, max_per_cell = int(samples), int(max_per_cell)
  if max_attempts is None:
    max_attempts = max(1, samples * 20)
  if (
    isinstance(max_attempts, bool)
    or int(max_attempts) != max_attempts
    or max_attempts < 1
  ):
    raise ValueError("max_attempts must be a positive integer")
  max_attempts = int(max_attempts)
  if not np.isfinite(voxel_size) or voxel_size <= 0:
    raise ValueError("voxel_size must be finite and positive")
  if not np.isfinite(min_joint_distance) or min_joint_distance < 0:
    raise ValueError("min_joint_distance must be finite and nonnegative")
  if not len(robot.eef_names):
    raise ValueError("The robot must define at least one EEF")
  output = Path(output).expanduser()
  if output.exists() and not force:
    raise FileExistsError(f"Refusing to overwrite library: {output}")
  dimension = int(robot.sample_dimension)
  if dimension < 0:
    raise ValueError("robot.sample_dimension must be nonnegative")
  engine = qmc.Sobol(d=dimension, scramble=True, seed=seed) if dimension else None
  block_size = 2 ** min(
    10, max(0, int(math.ceil(math.log2(min(samples, max_attempts)))))
  )
  configurations, poses, buckets = [], [], {}
  occupied = [set() for _ in robot.eef_names]
  rejected = {}
  attempted = 0
  started = time.monotonic()
  active = np.asarray(robot.active_dofs, dtype=np.int64)

  def reject(reason):
    rejected[reason] = rejected.get(reason, 0) + 1

  while len(configurations) < samples and attempted < max_attempts:
    unit = (
      engine.random(block_size) if engine is not None else np.empty((block_size, 0))
    )
    batch = np.asarray(robot.sample(unit), dtype=np.float64)
    if batch.shape != (block_size, robot.model.nq):
      raise ValueError("robot.sample returned an unexpected qpos shape")
    for configuration in batch:
      if len(configurations) >= samples or attempted >= max_attempts:
        break
      attempted += 1
      if not np.isfinite(configuration).all():
        reject("nonfinite_configuration")
        continue
      valid, reason = robot.valid(configuration)
      if not valid:
        reject(str(reason or "invalid_configuration"))
        continue
      pose = np.asarray(robot.fk(configuration), dtype=np.float64)
      error = _pose_error(pose, len(robot.eef_names))
      if pose.shape != (len(robot.eef_names), 7) or error:
        reject(error or "invalid_eef_pose_shape")
        continue
      scaled = np.floor(pose[:, :3] / voxel_size)
      if not np.isfinite(scaled).all() or np.any(
        np.abs(scaled) >= np.iinfo(np.int64).max
      ):
        reject("eef_position_outside_index_range")
        continue
      cells = scaled.astype(np.int64)
      key = tuple(cells.ravel())
      existing = buckets.get(key, [])
      if len(existing) >= max_per_cell:
        reject("joint_voxel_capacity")
        continue
      duplicate = False
      if min_joint_distance > 0:
        for row in existing:
          delta = np.asarray(robot.difference(configurations[row], configuration))
          if delta.shape != (robot.model.nv,) or not np.isfinite(delta).all():
            raise ValueError("robot.difference returned an invalid tangent difference")
          if np.linalg.norm(delta[active]) < min_joint_distance:
            duplicate = True
            break
      if duplicate:
        reject("near_duplicate_configuration")
        continue
      row = len(configurations)
      configurations.append(configuration.copy())
      poses.append(pose.copy())
      buckets.setdefault(key, []).append(row)
      for index, cell in enumerate(cells):
        occupied[index].add(tuple(cell))
    if progress is not None:
      progress(
        dict(
          attempted=attempted,
          kept=len(configurations),
          target=samples,
          max_attempts=max_attempts,
          elapsed_s=time.monotonic() - started,
          rejected=dict(rejected),
        )
      )
  if not configurations:
    raise RuntimeError(
      f"No valid configurations retained in {attempted} attempts: {rejected}"
    )
  qpos, eef_poses = np.stack(configurations), np.stack(poses)
  manifest = _json_value(robot.manifest)
  metadata = dict(
    format=FORMAT,
    created_utc=datetime.now(timezone.utc).isoformat(),
    model_fingerprint=robot.fingerprint,
    robot=manifest,
    eef_names=list(robot.eef_names),
    pose_frame="world",
    quaternion_order="wxyz",
    position_units="m",
    angular_units="rad",
    nq=int(robot.model.nq),
    nv=int(robot.model.nv),
    sampler="scipy.stats.qmc.Sobol(scramble=True)",
    seed=int(seed),
    sample_dimension=dimension,
    requested_samples=samples,
    attempted=attempted,
    kept=len(qpos),
    max_attempts=max_attempts,
    target_reached=len(qpos) >= samples,
    stop_reason="requested_samples_reached"
    if len(qpos) >= samples
    else "max_attempts_reached",
    voxel_size_m=float(voxel_size),
    max_per_joint_position_cell=max_per_cell,
    min_joint_distance=float(min_joint_distance),
    orientation_scale_m=0.1,
    joint_position_cells=len(buckets),
    per_eef_occupied_cells={
      name: len(occupied[i]) for i, name in enumerate(robot.eef_names)
    },
    sampling_bounds=manifest.get(
      "sampling_bounds", manifest.get("sampling", manifest.get("bounds"))
    ),
    observed_qpos_min=qpos.min(axis=0).tolist(),
    observed_qpos_max=qpos.max(axis=0).tolist(),
    observed_eef_position_min=eef_poses[..., :3].min(axis=0).tolist(),
    observed_eef_position_max=eef_poses[..., :3].max(axis=0).tolist(),
    rejected=rejected,
    elapsed_s=time.monotonic() - started,
    coverage_claim="Finite observed position-voxel coverage only; not exhaustive workspace coverage",
    validity_claim="RobotModel.valid checks only; no dynamic trajectory safety guarantee",
  )
  ConfigurationLibrary(robot, qpos, eef_poses, metadata)
  _atomic_save(output, qpos, eef_poses, metadata, force)
  return metadata
