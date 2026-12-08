"""Convert relative-pose HDF5 episodes into NPZ trajectories for ``omni_ik search``."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

# Pico logs store a local increment, ``inverse(T_previous) @ T_current``.
# search integrates that as ``T_t = T_{t-1} @ delta_t`` from the neutral EEF.
_DEFAULT_EEF = {
  "left_pose": "left_wrist",
  "right_pose": "right_wrist",
}
_POSE_COLUMNS = ("x", "y", "z", "qw", "qx", "qy", "qz")
_COLUMN_ALIASES = {"w": "qw"}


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
  return ordered


def _time_s(handle, frames):
  if "timestamp_ns" not in handle:
    raise ValueError("HDF5 episode is missing timestamp_ns")
  stamps = np.asarray(handle["timestamp_ns"][()], dtype=np.int64)
  if stamps.shape != (frames,):
    raise ValueError(f"timestamp_ns must have shape ({frames},), got {stamps.shape}")
  if np.any(np.diff(stamps.astype(np.float64)) <= 0):
    raise ValueError("timestamp_ns must be strictly increasing")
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
  """
  pairs = parse_keys(keys)
  root, files = _h5_files(source)
  written = []
  for episode in files:
    destination = _destination(root, episode, output)
    if destination.resolve() == episode.resolve():
      raise ValueError(f"--output must differ from the input episode: {episode}")
    written.append(_publish(destination, _episode(episode, pairs), force))
  return written
