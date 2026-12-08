"""Convert relative-pose HDF5 episodes into NPZ trajectories for ``omni_ik search``."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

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
_DEFAULT_EEF = {
  "left_pose": "left_wrist",
  "right_pose": "right_wrist",
}
_POSE_COLUMNS = ("x", "y", "z", "qw", "qx", "qy", "qz")
_COLUMN_ALIASES = {"w": "qw"}


class TimestampError(ValueError):
  """An episode clock cannot be used. The episode is skipped, not saved."""


def parse_keys(keys):
  """Return ``(h5_dataset, eef_name)`` pairs.

  ``left_pose`` and ``right_pose`` map to ``left_wrist`` and ``right_wrist``.
  An explicit ``dataset=eef_name`` item overrides that map. A bracketed list
  such as ``[left_pose, right_pose]`` is accepted as one argument.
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
    elif part not in _DEFAULT_EEF:
      known = ", ".join(sorted(_DEFAULT_EEF))
      raise ValueError(
        f"Unknown h5 key {part!r}. Use {known}, or dataset=eef_name."
      )
    else:
      key, name = part, _DEFAULT_EEF[part]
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


def _pose_wxyz(dataset):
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
  return _align_handle(ordered)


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


def _episode(path, pairs):
  import h5py

  with h5py.File(path, "r") as handle:
    missing = [key for key, _ in pairs if key not in handle]
    if missing:
      raise ValueError(f"{path} is missing datasets: {missing}")
    poses = [_pose_wxyz(handle[key]) for key, _ in pairs]
    frames = {array.shape[0] for array in poses}
    if len(frames) != 1:
      raise ValueError(f"{path} pose datasets have different frame counts")
    count = frames.pop()
    if count < 1:
      raise ValueError(f"{path} has no frames")
    time_s = _time_s(handle, count)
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


def trans(source, keys, output=None, *, force=False):
  """Write one NPZ per HDF5 episode.

  A file input writes one ``.npz``. A directory input writes every top-level
  ``*.h5``, preserving the numeric file stem. Omitted ``output`` places each
  NPZ next to its HDF5 source.

  An episode whose ``timestamp_ns`` is missing, the wrong length, or not
  strictly increasing is not written. The remaining episodes are still
  converted. Those episodes are returned in ``failures``. An output that
  already exists is left unchanged and returned in ``skipped``, unless
  ``force`` is set. Returns ``(written, failures, skipped)``.
  """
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
      arrays = _episode(episode, pairs)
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
