"""Convert relative-pose HDF5 episodes into NPZ trajectories for ``omni_ik search``."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

# Pico logs store a local increment, ``inverse(T_previous) @ T_current``.
# search integrates that as ``T_t = T_{t-1} @ delta_t`` from the neutral EEF.
# Robot world is x forward, y left, z up. The home tool is x left, y back, z up.
# The previous map sent handle +x/+y/+z to world forward/right/up. This map
# turns that result so down goes forward, forward goes right, and right goes up:
# handle +x to tool -x (world right), handle +y to tool +z (world up), and
# handle +z to tool +y (world back). ``M`` is symmetric and ``M @ M = I``.
_HANDLE_TO_TOOL = np.array(
  [
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
  ]
)
_DEFAULT_ABS = {
  "left_pose_abs": "left_wrist",
  "right_pose_abs": "right_wrist",
}
_DEFAULT_REL = [
  "left_pose",
  "right_pose",
]
_POSE_COLUMNS = ("x", "y", "z", "qw", "qx", "qy", "qz")
_OUTPUT_DT_S = 0.016
_COLUMN_ALIASES = {"w": "qw"}


class TimestampError(ValueError):
  """An episode clock cannot be used. The episode is skipped, not saved."""


def _rel_key(abs_key):
  """Return the relative dataset paired with one absolute dataset."""
  paired = dict(zip(_DEFAULT_ABS, _DEFAULT_REL))
  if abs_key in paired:
    return paired[abs_key]
  if str(abs_key).endswith("_abs"):
    return str(abs_key)[: -len("_abs")]
  raise ValueError(
    f"{abs_key} must be an absolute dataset ending in _abs; "
    "its relative dataset is the same name without _abs"
  )


def parse_keys(keys):
  """Return ``(h5_dataset, eef_name)`` pairs.

  ``left_pose_abs`` and ``right_pose_abs`` map to ``left_wrist`` and
  ``right_wrist``. An explicit ``dataset=eef_name`` item overrides that map.
  A bracketed list such as ``[left_pose_abs, right_pose_abs]`` is accepted
  as one argument. Each absolute dataset is later read with its relative
  pair (``left_pose_abs`` with ``left_pose``).
  """
  if isinstance(keys, str):
    keys = [keys]
  parts = []
  for item in keys:
    text = str(item).strip().strip("[]")
    parts.extend(piece.strip().strip("[]") for piece in text.split(",") if piece.strip())
  if not parts:
    raise ValueError("--keys must name at least one HDF5 dataset")
  parsed = []
  for part in parts:
    if "=" in part:
      key, name = (side.strip() for side in part.split("=", 1))
      if not key or not name:
        raise ValueError(f"Invalid key mapping: {part!r}")
    elif part not in _DEFAULT_ABS:
      known = ", ".join(sorted(_DEFAULT_ABS))
      raise ValueError(
        f"Unknown h5 key {part!r}. Use {known}, or dataset=eef_name."
      )
    else:
      key, name = part, _DEFAULT_ABS[part]
    parsed.append((key, name))
  if len({key for key, _ in parsed}) != len(parsed):
    raise ValueError("HDF5 keys must be unique")
  if len({name for _, name in parsed}) != len(parsed):
    raise ValueError("EEF names must be unique")
  return parsed


def _columns(dataset):
  raw = dataset.attrs.get("columns", "x,y,z,qx,qy,qz,qw")
  if isinstance(raw, bytes):
    raw = raw.decode()
  elif isinstance(raw, np.ndarray):
    raw = raw.item()
    if isinstance(raw, bytes):
      raw = raw.decode()
  names = []
  for part in str(raw).split(","):
    name = part.strip()
    names.append(_COLUMN_ALIASES.get(name, name))
  return names


def _ordered_pose(dataset):
  """Reorder one ``[T, 7]`` pose dataset into ``x,y,z,qw,qx,qy,qz``."""
  pose = np.asarray(dataset[()], dtype=np.float64)
  if pose.ndim != 2 or pose.shape[1] != 7:
    raise ValueError(f"{dataset.name} must have shape [T, 7], got {pose.shape}")
  if not np.isfinite(pose).all():
    raise ValueError(f"{dataset.name} contains non-finite values")
  columns = _columns(dataset)
  missing = [name for name in _POSE_COLUMNS if name not in columns]
  if missing or len(columns) != 7:
    raise ValueError(
      f"{dataset.name} columns must list x,y,z and a wxyz/xyzw quaternion, got {columns}"
    )
  ordered = pose[:, [columns.index(name) for name in _POSE_COLUMNS]]
  norms = np.linalg.norm(ordered[:, 3:], axis=1)
  if np.any(norms < 1e-12):
    raise ValueError(f"{dataset.name} contains a zero quaternion")
  ordered[:, 3:] /= norms[:, None]
  return ordered


def _rotation_deg(quaternion_wxyz):
  """Angle of each wxyz quaternion, in degrees."""
  cosine = np.clip(np.abs(quaternion_wxyz[..., 0]), 0.0, 1.0)
  return np.degrees(2.0 * np.arccos(cosine))


def _piece_counts(distance_m, angle_deg, max_distance_m, max_angle_deg):
  """How many equal pieces keep one delta inside both limits.

  8 cm against 3 cm needs 3 pieces, and 20 degrees against 6 degrees needs 4.
  The larger count is used, so every piece stays within both limits.
  """
  position = np.ceil(np.asarray(distance_m, dtype=np.float64) / max_distance_m - 1e-12)
  angle = np.ceil(np.asarray(angle_deg, dtype=np.float64) / max_angle_deg - 1e-12)
  return np.maximum(1, np.maximum(position, angle)).astype(int)


def _split_delta(pose, count):
  """Divide one wxyz increment into ``count`` equal translation and rotation steps."""
  count = int(count)
  if count == 1:
    return pose[None, :]
  step = Rotation.from_rotvec(Rotation.from_quat(pose[[4, 5, 6, 3]]).as_rotvec() / count)
  quaternion = step.as_quat()[[3, 0, 1, 2]]
  quaternion *= -1.0 if quaternion[0] < 0.0 else 1.0
  pieces = np.repeat(pose[None, :], count, axis=0)
  pieces[:, :3] = pose[:3] / count
  pieces[:, 3:] = quaternion
  return pieces


def _expand_deltas(relatives, max_distance_m, max_angle_deg):
  """Split each timestep by the hand that needs the most pieces."""
  counts = np.ones(len(relatives[0]), dtype=int)
  for relative in relatives:
    distance = np.linalg.norm(relative[:, :3], axis=1)
    counts = np.maximum(
      counts,
      _piece_counts(distance, _rotation_deg(relative[:, 3:]), max_distance_m, max_angle_deg),
    )
  expanded = []
  for relative in relatives:
    parts = [_split_delta(relative[index], counts[index]) for index in range(len(relative))]
    expanded.append(np.concatenate(parts, axis=0))
  return expanded


def _relative_from_absolute(absolute, relative):
  """Rebuild increments from absolute poses. Frame 0 keeps the logged increment."""
  result = np.array(relative, dtype=np.float64, copy=True)
  if len(absolute) < 2:
    return result
  previous = Rotation.from_quat(absolute[:-1, [4, 5, 6, 3]])
  current = Rotation.from_quat(absolute[1:, [4, 5, 6, 3]])
  result[1:, :3] = previous.inv().apply(absolute[1:, :3] - absolute[:-1, :3])
  quaternion = (previous.inv() * current).as_quat()[:, [3, 0, 1, 2]]
  quaternion *= np.where(quaternion[:, :1] < 0.0, -1.0, 1.0)
  result[1:, 3:] = quaternion
  return result


def _align_handle(pose):
  """Map one ``[T, 7]`` wxyz increment from the handle frame into the tool frame."""
  aligned = np.array(pose, dtype=np.float64, copy=True)
  aligned[:, :3] = pose[:, :3] @ _HANDLE_TO_TOOL.T
  mapped = np.einsum(
    "ij,tjk,kl->til",
    _HANDLE_TO_TOOL,
    Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix(),
    _HANDLE_TO_TOOL,
  )
  quaternion = Rotation.from_matrix(mapped).as_quat()[:, [3, 0, 1, 2]]
  quaternion *= np.where(quaternion[:, :1] < 0.0, -1.0, 1.0)
  aligned[:, 3:] = quaternion
  return aligned


def _time_s(handle, frames):
  if "timestamp_ns" not in handle:
    raise TimestampError("HDF5 episode is missing timestamp_ns")
  stamps = np.asarray(handle["timestamp_ns"][()], dtype=np.int64)
  if stamps.shape != (frames,):
    raise TimestampError(
      f"timestamp_ns must have shape ({frames},), got {stamps.shape}"
    )
  if stamps.size > 1 and np.any(stamps[1:] <= stamps[:-1]):
    raise TimestampError("timestamp_ns must be strictly increasing")
  return (stamps - stamps[0]).astype(np.float64) * 1e-9


def _episode(path, pairs, threshold_cm=None, rotation_deg=None):
  limits = None
  if threshold_cm is not None:
    limits = (float(threshold_cm) / 100.0, float(rotation_deg))
  with h5py.File(path, "r") as handle:
    needed = [name for key, _ in pairs for name in (key, _rel_key(key))]
    missing = [name for name in needed if name not in handle]
    if missing:
      raise ValueError(f"{path} is missing datasets: {missing}")
    relatives = []
    for key, _name in pairs:
      absolute = _ordered_pose(handle[key])
      relative = _ordered_pose(handle[_rel_key(key)])
      if absolute.shape != relative.shape:
        raise ValueError(f"{path} {key} and {_rel_key(key)} have different shapes")
      relatives.append(relative if limits is not None else _relative_from_absolute(absolute, relative))
    frames = {array.shape[0] for array in relatives}
    if len(frames) != 1:
      raise ValueError(f"{path} pose datasets have different frame counts")
    count = frames.pop()
    if count < 1:
      raise ValueError(f"{path} has no frames")
    logged_time = _time_s(handle, count)
    if limits is not None:
      relatives = _expand_deltas(relatives, *limits)
      time_s = np.arange(len(relatives[0]), dtype=np.float64) * _OUTPUT_DT_S
    else:
      time_s = logged_time
    poses = [_align_handle(relative) for relative in relatives]
  return {
    "eef_names": np.asarray([name for _, name in pairs], dtype=str),
    "eef_poses": np.stack(poses, axis=1),
    "time_s": time_s,
    "pose_mode": np.asarray("relative"),
    "coordinate_frame": np.asarray("default_eef"),
    "quaternion_order": np.asarray("wxyz"),
  }


def _h5_files(source):
  source = Path(source).expanduser()
  if source.is_file():
    if source.suffix.lower() != ".h5":
      raise ValueError("--input file must end in .h5")
    return source, [source]
  if not source.is_dir():
    raise ValueError(f"Input does not exist: {source}")
  files = [path for path in source.glob("*.h5") if path.is_file()]
  if not files:
    raise ValueError(f"No .h5 files in: {source}")

  def sort_key(path):
    return (0, int(path.stem)) if path.stem.isdigit() else (1, path.name)

  return source, sorted(files, key=sort_key)


def _destination(source, episode, output):
  if output is None:
    return episode.with_suffix(".npz")
  output = Path(output).expanduser()
  if source.is_file():
    if output.suffix.lower() != ".npz":
      raise ValueError("--output for one .h5 file must end in .npz")
    return output
  if output.suffix.lower() == ".npz":
    raise ValueError("--output must be a directory when --input is a folder")
  return output / f"{episode.stem}.npz"


def _publish(output, arrays, force):
  output = output.resolve()
  if output.exists() and not force:
    raise FileExistsError(f"Refusing to overwrite: {output}; pass --force explicitly")
  output.parent.mkdir(parents=True, exist_ok=True)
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
      np.savez_compressed(stream, **arrays)
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary, output)
    temporary = None
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)
  return output


def trans(source, keys, output=None, *, force=False, threshold_cm=None, rotation_deg=None):
  """Write one NPZ per HDF5 episode.

  A file input writes one ``.npz``. A directory input writes every top-level
  ``*.h5``, preserving the numeric file stem. Omitted ``output`` places each
  NPZ next to its HDF5 source.

  With both limits set, each relative delta is split into equal pieces. The
  piece count is the larger of ``ceil(distance / threshold_cm)`` and
  ``ceil(angle / rotation_deg)``, shared by both hands at that step. An 8 cm,
  20 degree delta against 3 cm and 6 degrees becomes four pieces. After every
  split, timestamps restart at the first sample and advance by 16 ms. Omit
  both limits to keep the logged increments and timestamps.

  An episode whose ``timestamp_ns`` is missing, the wrong length, or not
  strictly increasing is not written. The remaining episodes are still
  converted. Those episodes are returned in ``failures``. An output that
  already exists is left unchanged and returned in ``skipped``, unless
  ``force`` is set. Returns ``(written, failures, skipped)``.
  """
  if (threshold_cm is None) != (rotation_deg is None):
    raise ValueError("threshold_cm and rotation_deg must be given together")
  for name, value in (("threshold_cm", threshold_cm), ("rotation_deg", rotation_deg)):
    if value is not None and (not np.isfinite(value) or value <= 0):
      raise ValueError(f"{name} must be finite and positive")
  pairs = parse_keys(keys)
  root, files = _h5_files(source)
  written, failures, skipped = [], [], []
  for episode in files:
    destination = _destination(root, episode, output)
    if destination.resolve() == episode.resolve():
      raise ValueError(f"--output must differ from the input episode: {episode}")
    if destination.exists() and not force:
      skipped.append(destination)
      continue
    try:
      arrays = _episode(episode, pairs, threshold_cm, rotation_deg)
    except TimestampError as error:
      failures.append(
        {
          "input": episode,
          "error_type": type(error).__name__,
          "error": str(error),
        }
      )
      continue
    written.append(_publish(destination, arrays, force))
  return written, failures, skipped
