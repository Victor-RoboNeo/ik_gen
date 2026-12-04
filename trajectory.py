"""Complete EEF/whole-body trajectories without independently choosing IK branches.

Input EEF poses default to incremental local offsets from the configured default
pose. Each EEF starts at that pose and then follows ``T_t = T_{t-1} @ delta_t``.
Canonical outputs are world-frame ``xyz + wxyz``. Missing constraints use
complete NaN position/quaternion blocks. A successful result has passed every *sampled*
configuration/edge check; this is a kinematic result, not dynamic certification.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .kinematics import rotation, wxyz


def _names(value):
  array = np.asarray(value)
  if array.ndim != 1:
    raise ValueError("eef_names/joint_names must be a one-dimensional name list")
  names = [x.decode() if isinstance(x, bytes) else str(x) for x in array.tolist()]
  if len(names) != len(set(names)):
    raise ValueError("Duplicate EEF/joint names are ambiguous")
  return names


def _quat_error(actual, target):
  actual = actual / np.linalg.norm(actual, axis=-1, keepdims=True)
  target = target / np.linalg.norm(target, axis=-1, keepdims=True)
  # Relative-quaternion atan2 stays accurate near zero and treats q and -q alike.
  dot = np.abs(np.sum(actual * target, axis=-1)).clip(0, 1)
  chord = np.minimum(
    np.linalg.norm(actual - target, axis=-1), np.linalg.norm(actual + target, axis=-1)
  )
  return 4 * np.arctan2(chord, np.sqrt(np.maximum(0, 2 + 2 * dot)))


def _slerp(a, b, weight):
  dot = float(np.dot(a, b))
  if dot < 0:
    b, dot = -b, -dot
  dot = np.clip(dot, -1, 1)
  if dot > 0.9995:
    result = (1 - weight) * a + weight * b
  else:
    angle = np.arccos(dot)
    result = (np.sin((1 - weight) * angle) * a + np.sin(weight * angle) * b) / np.sin(
      angle
    )
  return result / np.linalg.norm(result)


def _errors(actual, target, position_mask, orientation_mask):
  count = len(target)
  position, orientation = np.full(count, np.nan), np.full(count, np.nan)
  position[position_mask] = np.linalg.norm(
    actual[position_mask, :3] - target[position_mask, :3], axis=-1
  )
  orientation[orientation_mask] = _quat_error(
    actual[orientation_mask, 3:], target[orientation_mask, 3:]
  )
  return position, orientation


def _within(errors, position_tolerance, orientation_tolerance):
  position, orientation = errors
  return np.all(
    position[np.isfinite(position)] <= position_tolerance + 1e-10
  ) and np.all(orientation[np.isfinite(orientation)] <= orientation_tolerance + 1e-10)


def _limit(value, nv, label):
  if value is None:
    return np.full(nv, np.inf)
  result = np.broadcast_to(np.asarray(value, dtype=float), (nv,)).copy()
  if np.isnan(result).any() or np.any(result <= 0):
    raise ValueError(f"{label} must be positive scalar/nv-vector, without NaN")
  return result


def _time(trajectory, frames):
  if "time_s" in trajectory:
    result = np.asarray(trajectory["time_s"], dtype=float)
    if result.shape != (frames,):
      raise ValueError(f"time_s must have shape ({frames},)")
  elif "fps" in trajectory:
    fps = np.asarray(trajectory["fps"], dtype=float)
    if fps.size != 1 or not np.isfinite(fps).all() or float(fps.item()) <= 0:
      raise ValueError("fps must be a finite positive scalar")
    result = np.arange(frames, dtype=float) / float(fps.item())
  else:
    raise ValueError("Trajectory must provide time_s or a positive fps")
  if not np.isfinite(result).all() or np.any(np.diff(result) <= 0):
    raise ValueError("time_s must be finite and strictly increasing")
  return result


def _compose_relative(anchor, deltas, position_mask, orientation_mask):
  """Integrate ``T_t = T_{t-1} @ delta_t``, starting from one default pose.

  A NaN position or quaternion block stays unconstrained and does not advance
  that component. Translation uses the orientation from before this frame's
  rotation increment.
  """
  running_position = np.array(anchor[:3], dtype=float, copy=True)
  running_rotation = rotation(anchor[3:])
  for frame in range(len(deltas)):
    if position_mask[frame]:
      running_position = running_position + running_rotation.apply(deltas[frame, :3])
      deltas[frame, :3] = running_position
    if orientation_mask[frame]:
      running_rotation = running_rotation * rotation(deltas[frame, 3:])
      deltas[frame, 3:] = wxyz(running_rotation)


def normalize_eef_trajectory(robot, trajectory):
  """Copy EEF targets into absolute world coordinates before IK or encoding.

  Untagged inputs are incremental local ``xyz + wxyz`` offsets. Each EEF starts
  at ``robot.fk(robot.neutral)`` and then follows ``T_t = T_{t-1} @ delta_t``.
  The anchor never uses the measured or initial configuration. Explicit
  ``coordinate_frame='world'`` retains the historical absolute-input convention.
  Returned absolute/world tags make this idempotent.
  """
  result = dict(trajectory)

  def convention(key, default):
    if key not in trajectory:
      return default
    value = np.asarray(trajectory[key])
    if value.ndim != 0:
      raise ValueError(f"{key} must be a scalar string")
    item = value.item()
    return item.decode() if isinstance(item, bytes) else str(item)

  mode = convention("pose_mode", None)
  frame = convention("coordinate_frame", None)
  order = convention("quaternion_order", "wxyz")
  if order != "wxyz":
    raise ValueError("quaternion_order must be 'wxyz'; convert the input explicitly")
  if frame not in (None, "world", "default_eef"):
    raise ValueError("coordinate_frame must be 'world' or 'default_eef'")
  if mode is None:
    mode = "absolute" if frame == "world" else "relative"
  if mode not in ("relative", "absolute"):
    raise ValueError("pose_mode must be 'relative' or 'absolute'")
  expected = "default_eef" if mode == "relative" else "world"
  if frame is not None and frame != expected:
    raise ValueError(f"pose_mode={mode!r} requires coordinate_frame={expected!r}")
  result.update(
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"),
  )
  if "eef_poses" not in trajectory:
    return result
  if "eef_names" not in trajectory:
    raise ValueError("eef_poses requires explicit eef_names")
  names = _names(trajectory["eef_names"])
  unknown = set(names) - set(robot.eef_names)
  if unknown:
    raise ValueError(f"Unknown EEF names: {sorted(unknown)}")
  poses = np.array(trajectory["eef_poses"], dtype=float, copy=True)
  if poses.ndim != 3 or poses.shape[1:] != (len(names), 7):
    raise ValueError(f"eef_poses must have shape (T, {len(names)}, 7)")
  if np.isinf(poses).any():
    raise ValueError("Use NaN for missing EEF blocks; infinity is invalid")
  for width, block in [(3, poses[..., :3]), (4, poses[..., 3:])]:
    finite = np.isfinite(block).sum(-1)
    if np.any((finite != 0) & (finite != width)):
      raise ValueError("Each EEF xyz/quaternion block must be all finite or all NaN")
  for key, block in [
    ("position_constraint_mask", poses[..., :3]),
    ("orientation_constraint_mask", poses[..., 3:]),
  ]:
    if key in trajectory:
      mask = np.asarray(trajectory[key])
      if mask.shape != poses.shape[:2] or mask.dtype.kind != "b":
        raise ValueError(f"{key} must be a boolean [T, E] array matching eef_poses")
      block[~mask] = np.nan
  pmask = np.isfinite(poses[..., :3]).all(-1)
  omask = np.isfinite(poses[..., 3:]).all(-1)
  if omask.any():
    norms = np.linalg.norm(poses[..., 3:][omask], axis=-1)
    if np.any(norms < 1e-12):
      raise ValueError("A finite EEF quaternion cannot have zero norm")
    poses[..., 3:][omask] /= norms[:, None]
  if mode == "relative" and (pmask.any() or omask.any()):
    default = robot.fk(robot.neutral)
    for column, name in enumerate(names):
      anchor = default[robot.eef_names.index(name)]
      _compose_relative(anchor, poses[:, column], pmask[:, column], omask[:, column])
  result.update(
    eef_names=np.asarray(names, dtype=str),
    eef_poses=poses,
    position_constraint_mask=pmask,
    orientation_constraint_mask=omask,
  )
  return result


def _constraints(robot, trajectory, frames):
  trajectory = normalize_eef_trajectory(robot, trajectory)
  count = len(robot.eef_names)
  target = np.full((frames, count, 7), np.nan)
  if "eef_poses" not in trajectory:
    return target, np.zeros((frames, count), bool), np.zeros((frames, count), bool)
  names = _names(trajectory["eef_names"])
  poses = trajectory["eef_poses"]
  if poses.shape != (frames, len(names), 7):
    raise ValueError(f"eef_poses must have shape ({frames}, {len(names)}, 7)")
  for column, name in enumerate(names):
    target[:, robot.eef_names.index(name)] = poses[:, column]
  pmask = np.isfinite(target[..., :3]).all(-1)
  omask = np.isfinite(target[..., 3:]).all(-1)
  return target, pmask, omask


def _edge(
  robot,
  first,
  second,
  dt,
  velocity_limit,
  substeps,
  target0,
  target1,
  p0,
  p1,
  o0,
  o1,
  position_tolerance,
  orientation_tolerance,
):
  delta = robot.difference(first, second)
  if np.any(np.abs(delta / dt) > velocity_limit + 1e-10):
    return False, "velocity_limit", np.inf
  pmask, omask = p0 & p1, o0 & o1
  for alpha in np.linspace(0, 1, substeps + 2)[1:-1]:
    q = robot.interpolate(first, second, float(alpha))
    okay, reason = robot.valid(q)
    if not okay:
      return False, f"interpolated_{reason}", np.inf
    if pmask.any() or omask.any():
      expected = np.full_like(target0, np.nan)
      expected[pmask, :3] = (1 - alpha) * target0[pmask, :3] + alpha * target1[
        pmask, :3
      ]
      for index in np.flatnonzero(omask):
        expected[index, 3:] = _slerp(target0[index, 3:], target1[index, 3:], alpha)
      if not _within(
        _errors(robot.fk(q), expected, pmask, omask),
        position_tolerance,
        orientation_tolerance,
      ):
        return False, "interpolated_eef_error", np.inf
  return True, "ok", float(np.dot(delta, delta) / dt)


def _rates(robot, qpos, time_s):
  nv, count = robot.model.nv, len(qpos)
  qvel, qacc = np.zeros((count, nv)), np.zeros((count, nv))
  if count > 1:
    dt = np.diff(time_s)
    velocity = np.asarray(
      [
        robot.difference(a, b) / step
        for a, b, step in zip(qpos[:-1], qpos[1:], dt, strict=True)
      ]
    )
    qvel[0], qvel[1:] = velocity[0], velocity
    if count > 2:
      qacc[1:-1] = 2 * np.diff(velocity, axis=0) / (dt[:-1] + dt[1:])[:, None]
      qacc[0], qacc[-1] = qacc[1], qacc[-2]
  return qvel, qacc


def _unique(robot, values, q, tolerance=1e-4):
  return all(np.linalg.norm(robot.difference(old, q)) > tolerance for old in values)


def _candidates(
  robot,
  library,
  target,
  pmask,
  omask,
  previous,
  count,
  retrieval_count,
  position_tolerance,
  orientation_tolerance,
):
  seeds = [np.asarray(q, float).copy() for q in previous]
  seeds.extend(library.qpos[library.query(target, pmask, omask, k=retrieval_count)])
  seeds.append(robot.neutral)
  refined, used, failures = [], [], Counter()
  for seed in seeds:
    if not _unique(robot, used, seed):
      continue
    used.append(seed)
    q, info = robot.refine(
      seed,
      target,
      pmask,
      omask,
      position_tolerance=position_tolerance,
      orientation_tolerance=orientation_tolerance,
      max_iterations=80,
    )
    if not info.get("success", False):
      failures[str(info.get("reason", "refinement_failed"))] += 1
      continue
    q = np.asarray(q, dtype=float)
    okay, reason = robot.valid(q)
    if not okay:
      failures[str(reason)] += 1
      continue
    if not _within(
      _errors(robot.fk(q), target, pmask, omask),
      position_tolerance,
      orientation_tolerance,
    ):
      failures["eef_tolerance"] += 1
      continue
    if _unique(robot, refined, q):
      refined.append(q)
  if len(refined) > count:
    # Keep a diverse finite set, rather than filling it with one near-identical branch.
    selected = [refined[0]]
    remaining = list(range(1, len(refined)))
    while len(selected) < count:
      index = max(
        remaining,
        key=lambda i: min(
          np.linalg.norm(robot.difference(q, refined[i])) for q in selected
        ),
      )
      selected.append(refined[index])
      remaining.remove(index)
    refined = selected
  return refined, failures


def complete_trajectory(
  robot,
  trajectory,
  library=None,
  *,
  candidates=8,
  retrieval_count=32,
  position_tolerance=0.01,
  orientation_tolerance=np.pi / 90,
  max_velocity=None,
  max_acceleration=None,
  edge_substeps=3,
  initial_qpos=None,
):
  """Return complete FK and a validated joint path, or raise ``ValueError``.

  A qpos/joint_pos path is preserved exactly. Otherwise a finite IK candidate
  graph is solved globally with a first-order minimum squared-rate objective.
  Acceleration is checked afterwards: an acceleration failure does not prove
  that no other graph path satisfies it. ``initial_qpos`` fixes frame zero and
  must satisfy its targets; prepend a timed transition for another initial pose.
  Omitted limits use ``robot.config`` velocity_limits/acceleration_limits when
  configured; otherwise that limit remains unbounded. Limits follow model.nv.
  """
  if (
    not isinstance(candidates, int)
    or candidates < 1
    or not isinstance(retrieval_count, int)
    or retrieval_count < candidates
    or not isinstance(edge_substeps, int)
    or edge_substeps < 1
  ):
    raise ValueError(
      "Need candidates >= 1, retrieval_count >= candidates, edge_substeps >= 1"
    )
  if (
    not np.isfinite(position_tolerance)
    or position_tolerance <= 0
    or not np.isfinite(orientation_tolerance)
    or orientation_tolerance <= 0
  ):
    raise ValueError("EEF tolerances must be finite and positive")
  supplied_qpos = "qpos" in trajectory or "joint_pos" in trajectory
  if "qpos" in trajectory:
    qpos = np.asarray(trajectory["qpos"], dtype=float)
  elif "joint_pos" in trajectory:
    if "joint_names" not in trajectory:
      raise ValueError("joint_pos requires explicit joint_names")
    qpos = np.asarray(
      robot.qpos_from_joints(
        trajectory["joint_pos"],
        _names(trajectory["joint_names"]),
        root_pos_w=trajectory.get("root_pos_w"),
        root_quat_w=trajectory.get("root_quat_w"),
      ),
      dtype=float,
    )
  else:
    if "eef_poses" not in trajectory:
      raise ValueError("Provide qpos, named joint_pos, or named eef_poses")
    poses = np.asarray(trajectory["eef_poses"])
    if poses.ndim != 3:
      raise ValueError("eef_poses must be a [T, E, 7] array")
    qpos = None
  frames = len(qpos) if supplied_qpos else len(poses)
  if frames < 1:
    raise ValueError("A trajectory needs at least one frame")
  if supplied_qpos and (
    qpos.shape != (frames, robot.model.nq) or not np.isfinite(qpos).all()
  ):
    raise ValueError(f"qpos must be a finite [T, {robot.model.nq}] array")
  time_s = _time(trajectory, frames)
  target, pmask, omask = _constraints(robot, trajectory, frames)
  config = getattr(robot, "config", {})
  if max_velocity is None:
    max_velocity = config.get("velocity_limits")
  if max_acceleration is None:
    max_acceleration = config.get("acceleration_limits")
  velocity_limit = _limit(max_velocity, robot.model.nv, "max_velocity")
  acceleration_limit = _limit(max_acceleration, robot.model.nv, "max_acceleration")
  counts, chosen_indices, rejected_edges = [], None, Counter()
  initial = None
  if initial_qpos is not None:
    initial = np.asarray(initial_qpos, dtype=float)
    if initial.shape != (robot.model.nq,) or not np.isfinite(initial).all():
      raise ValueError(f"initial_qpos must be a finite ({robot.model.nq},) vector")
    okay, reason = robot.valid(initial)
    if not okay:
      raise ValueError(f"initial_qpos is invalid: {reason}")
  if not supplied_qpos:
    if library is None:
      raise ValueError("EEF-only completion requires a configuration library")
    unconstrained = np.flatnonzero(~(pmask | omask).any(-1))
    if len(unconstrained):
      raise ValueError(f"EEF frame {int(unconstrained[0])} has no finite constraint")
    layers, costs, parents = [], [], []
    for frame in range(frames):
      if frame == 0 and initial is not None:
        if not _within(
          _errors(robot.fk(initial), target[0], pmask[0], omask[0]),
          position_tolerance,
          orientation_tolerance,
        ):
          raise ValueError(
            "initial_qpos does not satisfy EEF frame 0; add a timed transition"
          )
        choices, failures = [initial.copy()], {}
      else:
        choices, failures = _candidates(
          robot,
          library,
          target[frame],
          pmask[frame],
          omask[frame],
          layers[-1] if layers else [],
          candidates,
          retrieval_count,
          position_tolerance,
          orientation_tolerance,
        )
      if not choices:
        raise ValueError(f"No feasible IK candidate at frame {frame}: {dict(failures)}")
      counts.append(len(choices))
      current = np.full(len(choices), np.inf)
      parent = np.full(len(choices), -1, dtype=int)
      if frame == 0:
        for j, q in enumerate(choices):
          d = robot.difference(robot.neutral, q)
          current[j] = 1e-6 * float(d @ d)
      else:
        dt = time_s[frame] - time_s[frame - 1]
        for j, q in enumerate(choices):
          for i, old in enumerate(layers[-1]):
            if not np.isfinite(costs[-1][i]):
              continue
            okay, reason, cost = _edge(
              robot,
              old,
              q,
              dt,
              velocity_limit,
              edge_substeps,
              target[frame - 1],
              target[frame],
              pmask[frame - 1],
              pmask[frame],
              omask[frame - 1],
              omask[frame],
              position_tolerance,
              orientation_tolerance,
            )
            if not okay:
              rejected_edges[reason] += 1
              continue
            candidate_cost = costs[-1][i] + cost
            if candidate_cost < current[j]:
              current[j], parent[j] = candidate_cost, i
      if not np.isfinite(current).any():
        raise ValueError(
          f"No continuous candidate path reaches frame {frame}; "
          f"rejected edges: {dict(rejected_edges)}"
        )
      # Prune dead candidates before propagating them as subsequent-frame seeds.
      live = np.flatnonzero(np.isfinite(current))
      layers.append([choices[i] for i in live])
      costs.append(current[live])
      parents.append(parent[live])
    chosen_indices = np.empty(frames, dtype=int)
    chosen_indices[-1] = int(np.argmin(costs[-1]))
    for frame in range(frames - 1, 0, -1):
      chosen_indices[frame - 1] = parents[frame][chosen_indices[frame]]
    qpos = np.asarray([layers[t][chosen_indices[t]] for t in range(frames)])
  if supplied_qpos and initial is not None:
    if np.linalg.norm(robot.difference(initial, qpos[0])) > 1e-8:
      raise ValueError("Supplied qpos frame 0 differs from initial_qpos")
  actual = []
  for frame, q in enumerate(qpos):
    okay, reason = robot.valid(q)
    if not okay:
      raise ValueError(f"Invalid configuration at frame {frame}: {reason}")
    pose = robot.fk(q)
    if not _within(
      _errors(pose, target[frame], pmask[frame], omask[frame]),
      position_tolerance,
      orientation_tolerance,
    ):
      raise ValueError(f"EEF tolerance exceeded at frame {frame}")
    actual.append(pose)
  # This also validates existing joint trajectories; inverse paths are rechecked
  # after selection rather than assuming candidate-node validity implies edges.
  for frame in range(1, frames):
    okay, reason, _ = _edge(
      robot,
      qpos[frame - 1],
      qpos[frame],
      time_s[frame] - time_s[frame - 1],
      velocity_limit,
      edge_substeps,
      target[frame - 1],
      target[frame],
      pmask[frame - 1],
      pmask[frame],
      omask[frame - 1],
      omask[frame],
      position_tolerance,
      orientation_tolerance,
    )
    if not okay:
      raise ValueError(f"Invalid segment {frame - 1}->{frame}: {reason}")
  qvel, qacc = _rates(robot, qpos, time_s)
  violation = np.argwhere(np.abs(qacc) > acceleration_limit[None] + 1e-10)
  if len(violation):
    frame, dof = map(int, violation[0])
    raise ValueError(
      f"Acceleration limit exceeded at frame {frame}, dof {dof}; "
      "first-order graph selection does not search acceleration states"
    )
  actual = np.asarray(actual)
  error = [
    _errors(pose, goal, p, o)
    for pose, goal, p, o in zip(actual, target, pmask, omask, strict=True)
  ]
  metadata = {
    "format": "supermimic-ik-trajectory-v1",
    "model_fingerprint": robot.fingerprint,
    "mode": "fk_completion" if supplied_qpos else "candidate_graph_ik",
    "pose_mode": "absolute",
    "coordinate_frame": "world",
    "quaternion_order": "wxyz",
    "position_unit": "m",
    "joint_angle_unit": "rad",
    "frames": frames,
    "position_tolerance_m": float(position_tolerance),
    "orientation_tolerance_rad": float(orientation_tolerance),
    "candidate_counts": counts,
    "rejected_edges": dict(rejected_edges),
    "edge_interior_samples": edge_substeps,
    "target_interpolation": "linear xyz, shortest-arc quaternion slerp; shared constraints only",
    "objective": "sum squared tangent joint displacement / interval duration",
    "acceleration_handling": "post-selection finite-difference validation",
    "continuous_collision_certified": False,
    "dynamic_balance_certified": False,
    "graph_global_optimum_scope": "retained finite candidates and sampled valid edges only",
  }
  result = dict(
    qpos=qpos,
    qvel=qvel,
    qacc=qacc,
    time_s=time_s,
    eef_poses=actual,
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"),
    position_unit=np.asarray("m"),
    joint_angle_unit=np.asarray("rad"),
    eef_names=np.asarray(robot.eef_names, dtype=str),
    target_eef_poses=target,
    target_eef_names=np.asarray(robot.eef_names, dtype=str),
    position_constraint_mask=pmask,
    orientation_constraint_mask=omask,
    position_error_m=np.asarray([row[0] for row in error]),
    orientation_error_rad=np.asarray([row[1] for row in error]),
    metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)),
  )
  if hasattr(robot, "scalar"):
    joint_names = list(robot.scalar)
    qpos_columns = [robot.scalar[name][1] for name in joint_names]
    result["joint_names"] = np.asarray(joint_names, dtype=str)
    result["joint_pos"] = qpos[:, qpos_columns].copy()
  if getattr(robot, "free_joint", None) is not None:
    root_address = int(robot.model.jnt_qposadr[robot.free_joint])
    result["root_pos_w"] = qpos[:, root_address : root_address + 3].copy()
    result["root_quat_w"] = qpos[:, root_address + 3 : root_address + 7].copy()
  if chosen_indices is not None:
    result["selected_candidate_indices"] = chosen_indices
  return result


def load_trajectory(path, *, clip=None):
  """Read safe NPZ, or one clip of the repository's named-joint NPY format."""
  path = Path(path)
  if path.is_file():
    if path.suffix != ".npz":
      raise ValueError("Trajectory file must be .npz (pickle is not supported)")
    with np.load(path, allow_pickle=False) as archive:
      result = {name: archive[name].copy() for name in archive.files}
    if clip is not None:
      raise ValueError("--clip applies only to a motion directory")
    return result
  if not path.is_dir():
    raise ValueError(f"Trajectory does not exist: {path}")
  names_path = path / "joint_names.json"
  if not names_path.is_file() or not (path / "joint_pos.npy").is_file():
    raise ValueError("Motion directory needs joint_pos.npy and joint_names.json")
  names = json.loads(names_path.read_text())
  if isinstance(names, dict):
    names = names.get("joint_names")
  if not isinstance(names, list):
    raise ValueError("joint_names.json must contain a list of names")
  result = {"joint_names": np.asarray(names, dtype=str)}
  for name in ["joint_pos", "root_pos_w", "root_quat_w", "time_s"]:
    filename = path / (name + ".npy")
    if filename.is_file():
      result[name] = np.load(filename, allow_pickle=False, mmap_mode="r")
  frames = len(result["joint_pos"])
  start, end = 0, frames
  ends_path = path / "motion_ends.npy"
  if ends_path.is_file():
    ends = np.load(ends_path, allow_pickle=False)
    if (
      ends.ndim != 1
      or not np.issubdtype(ends.dtype, np.integer)
      or not len(ends)
      or np.any(np.diff(np.r_[0, ends]) <= 0)
      or int(ends[-1]) != frames
    ):
      raise ValueError(
        "motion_ends must be increasing integer exclusive ends covering all frames"
      )
    if clip is None and len(ends) > 1:
      raise ValueError(
        "Directory contains multiple motion clips; choose --clip explicitly"
      )
    clip = 0 if clip is None else clip
    if not isinstance(clip, int) or not 0 <= clip < len(ends):
      raise ValueError(f"clip must be an integer in [0, {len(ends) - 1}]")
    start, end = (0 if clip == 0 else int(ends[clip - 1])), int(ends[clip])
  elif clip not in (None, 0):
    raise ValueError("Directory without motion_ends.npy contains only clip 0")
  for name in ["joint_pos", "root_pos_w", "root_quat_w", "time_s"]:
    if name in result:
      if len(result[name]) != frames:
        raise ValueError(f"{name} length does not match joint_pos")
      result[name] = np.asarray(result[name][start:end])
  if "time_s" in result:
    result["time_s"] = result["time_s"] - result["time_s"][0]
  elif (path / "fps.npy").is_file():
    result["fps"] = np.load(path / "fps.npy", allow_pickle=False)
  elif (path / "metadata.json").is_file():
    metadata = json.loads((path / "metadata.json").read_text())
    for name in ["fps", "frame_rate", "sample_rate_hz"]:
      if name in metadata:
        result["fps"] = np.asarray(metadata[name])
        break
    if "fps" not in result and "dt" in metadata:
      result["fps"] = np.asarray(1 / float(metadata["dt"]))
  if "time_s" not in result and "fps" not in result:
    raise ValueError(
      "Motion directory must declare fps (fps.npy/metadata.json) or time_s.npy"
    )
  return result
