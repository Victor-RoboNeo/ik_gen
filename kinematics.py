"""MuJoCo kinematics and constrained, manifold-aware local IK. No robot client."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def rotation(quaternion):
  """Convert scalar-first quaternions, treating q and -q identically."""
  q = np.asarray(quaternion, dtype=float)
  if q.shape[-1] != 4 or not np.isfinite(q).all():
    raise ValueError("Expected finite wxyz quaternions")
  norm = np.linalg.norm(q, axis=-1, keepdims=True)
  if (norm < 1e-12).any():
    raise ValueError("Zero quaternion")
  q = q / norm
  return Rotation.from_quat(q[..., [1, 2, 3, 0]])


def wxyz(rot):
  return rot.as_quat()[..., [3, 0, 1, 2]]


def pose_error(actual, target):
  """World-frame translation and shortest SO(3) rotation errors, target - actual."""
  actual, target = np.asarray(actual), np.asarray(target)
  return (
    target[..., :3] - actual[..., :3],
    (rotation(target[..., 3:]) * rotation(actual[..., 3:]).inv()).as_rotvec(),
  )


class RobotModel:
  """Scalar/optional ball-joint sampling, bounded planar free base, named EEFs.

  Non-active coordinates are fixed to the configured neutral configuration.
  Ball joints stay fixed unless named in active_ball_joints. Their configured
  ball_joint_ranges are positive angular radii in radians about neutral, at
  most pi and no larger than a native cone limit. Quaternion coordinates are
  never treated as scalar joint values. All poses are world xyz+wxyz.
  """

  def __init__(self, config, *, base_dir=None):
    if isinstance(config, (str, Path)):
      config_path = Path(config).resolve()
      raw = json.loads(config_path.read_text())
      base_dir = config_path.parent
    else:
      raw = dict(config)
      base_dir = Path(base_dir or ".").resolve()
    allowed = {
      "model_path",
      "end_effectors",
      "active_joints",
      "active_ball_joints",
      "joint_ranges",
      "ball_joint_ranges",
      "locked_joints",
      "neutral_joints",
      "keyframe",
      "free_base",
      "collision_check",
      "penetration_tolerance",
      "workspace_bounds",
      "velocity_limits",
      "acceleration_limits",
      "build",
      "description",
    }
    unknown = set(raw) - allowed
    if unknown:
      raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    self.config = raw
    self.path = (Path(base_dir) / raw["model_path"]).resolve()
    self.model = m = mujoco.MjModel.from_xml_path(str(self.path))
    self.data = mujoco.MjData(m)
    self.neutral = m.qpos0.copy()
    if "keyframe" in raw:
      kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, raw["keyframe"])
      if kid < 0:
        raise ValueError(f"Unknown keyframe: {raw['keyframe']}")
      self.neutral[:] = m.key_qpos[kid]
    self.scalar = {}
    self.ball = {}
    self.free_joint = None
    for j in range(m.njnt):
      name = m.joint(j).name
      kind = m.jnt_type[j]
      if kind in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
        self.scalar[name] = (j, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))
      elif kind == int(mujoco.mjtJoint.mjJNT_BALL):
        self.ball[name] = (j, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))
      elif kind == int(mujoco.mjtJoint.mjJNT_FREE):
        if self.free_joint is not None:
          raise ValueError("Only one floating root is supported")
        self.free_joint = j
    for key in ("neutral_joints", "locked_joints", "joint_ranges"):
      bad = set(raw.get(key, {})) - set(self.scalar)
      if bad:
        raise ValueError(f"{key} references unknown/non-scalar joints: {sorted(bad)}")
    for name, value in {
      **raw.get("neutral_joints", {}),
      **raw.get("locked_joints", {}),
    }.items():
      self.neutral[self.scalar[name][1]] = float(value)
    active = raw.get("active_joints", list(self.scalar))
    if len(set(active)) != len(active) or set(active) - set(self.scalar):
      raise ValueError("active_joints must contain distinct scalar joint names")
    conflict = set(active) & set(raw.get("locked_joints", {}))
    if conflict and "active_joints" in raw:
      raise ValueError(f"Joints are both active and locked: {sorted(conflict)}")
    self.active_names = [n for n in active if n not in raw.get("locked_joints", {})]
    self.active_qpos = np.array(
      [self.scalar[n][1] for n in self.active_names], dtype=int
    )
    self.active_dofs = np.array(
      [self.scalar[n][2] for n in self.active_names], dtype=int
    )
    ranges = []
    for name in self.active_names:
      j, _, _ = self.scalar[name]
      bounds = raw.get("joint_ranges", {}).get(name)
      if bounds is None:
        if not m.jnt_limited[j]:
          raise ValueError(
            f"Active unlimited joint {name!r} needs explicit joint_ranges"
          )
        bounds = m.jnt_range[j]
      bounds = np.asarray(bounds, float)
      if (
        bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]
      ):
        raise ValueError(f"Invalid range for {name}")
      if m.jnt_limited[j] and (
        bounds[0] < m.jnt_range[j, 0] - 1e-9 or bounds[1] > m.jnt_range[j, 1] + 1e-9
      ):
        raise ValueError(f"Sampling range for {name} exceeds model joint limits")
      ranges.append(bounds)
    self.ranges = np.array(ranges, dtype=float).reshape(-1, 2)
    active_ball = raw.get("active_ball_joints", [])
    if (
      not isinstance(active_ball, list)
      or len(set(active_ball)) != len(active_ball)
      or set(active_ball) - set(self.ball)
    ):
      raise ValueError("active_ball_joints must contain distinct ball joint names")
    ball_ranges = raw.get("ball_joint_ranges", {})
    if not isinstance(ball_ranges, dict) or set(ball_ranges) - set(self.ball):
      raise ValueError("ball_joint_ranges must map known ball joints to angular radii")
    # Validate every declared radius, including currently inactive joints.
    self.ball_native_limits = {}
    for name, (j, a, _) in self.ball.items():
      self.ball_native_limits[name] = (
        min(float(m.jnt_range[j, 1]), np.pi) if m.jnt_limited[j] else np.pi
      )
      if (
        not np.isfinite(self.ball_native_limits[name])
        or self.ball_native_limits[name] <= 0
      ):
        raise ValueError(f"Invalid native cone angle for ball joint {name!r}")
      quat = self.neutral[a : a + 4]
      if abs(np.linalg.norm(quat) - 1) > 1e-5:
        raise ValueError(f"Neutral ball joint {name!r} must have a unit quaternion")
      if rotation(quat).magnitude() > self.ball_native_limits[name] + 1e-8:
        raise ValueError(f"Neutral ball joint {name!r} exceeds its native cone")
    for name, value in ball_ranges.items():
      angle = np.asarray(value, dtype=float)
      if (
        isinstance(value, (bool, np.bool_))
        or angle.shape != ()
        or not np.isfinite(angle)
        or angle <= 0
        or angle > np.pi
        or angle > self.ball_native_limits[name] + 1e-10
      ):
        raise ValueError(
          f"ball_joint_ranges[{name!r}] must be a positive radian radius <= pi and the native cone"
        )
    self.active_ball_names = list(active_ball)
    self.ball_ranges, self.ball_neutral = {}, {}
    ball_dofs = []
    for name in self.active_ball_names:
      j, a, d = self.ball[name]
      if name not in ball_ranges and not m.jnt_limited[j]:
        raise ValueError(
          f"Active unlimited ball joint {name!r} needs explicit ball_joint_ranges"
        )
      self.ball_ranges[name] = float(
        ball_ranges.get(name, self.ball_native_limits[name])
      )
      self.ball_neutral[name] = rotation(self.neutral[a : a + 4])
      ball_dofs.extend(range(d, d + 3))
    self.active_dofs = np.concatenate(
      [self.active_dofs, np.asarray(ball_dofs, dtype=int)]
    )
    self.free_base = raw.get("free_base")
    self.base_qadr = self.base_dadr = None
    if self.free_base is not None:
      cfg = self.free_base
      j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, cfg["joint"])
      if j < 0 or m.jnt_type[j] != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError("free_base.joint must name the model's floating root")
      self.base_qadr, self.base_dadr = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
      self.base_bounds = np.asarray(
        [cfg["position_lower"], cfg["position_upper"]], float
      )
      self.yaw_bounds = np.asarray(cfg.get("yaw_range", [0.0, 0.0]), float)
      if self.base_bounds.shape != (2, 3) or self.yaw_bounds.shape != (2,):
        raise ValueError("Invalid free-base position/yaw bounds")
      if (
        not np.isfinite(self.base_bounds).all()
        or not np.isfinite(self.yaw_bounds).all()
        or (self.base_bounds[0] > self.base_bounds[1]).any()
        or self.yaw_bounds[0] > self.yaw_bounds[1]
      ):
        raise ValueError("Invalid free-base bounds")
      if self.yaw_bounds[0] < -np.pi or self.yaw_bounds[1] > np.pi:
        raise ValueError("free_base yaw_range must stay within [-pi, pi]")
      self.base_rotation = rotation(
        self.neutral[self.base_qadr + 3 : self.base_qadr + 7]
      )
      if not np.allclose(
        self.base_rotation.apply([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0], atol=1e-7
      ):
        raise ValueError("Planar free-base sampling requires an upright neutral root")
      self.base_components = np.flatnonzero(self.base_bounds[1] > self.base_bounds[0])
      extra = [self.base_dadr + int(k) for k in self.base_components]
      if self.yaw_bounds[1] > self.yaw_bounds[0]:
        extra.append(self.base_dadr + 5)
      self.active_dofs = np.concatenate([self.active_dofs, np.array(extra, int)])
    self.sample_dimension = len(self.active_names) + 3 * len(self.active_ball_names)
    if self.free_base is not None:
      self.sample_dimension += len(self.base_components) + int(
        self.yaw_bounds[1] > self.yaw_bounds[0]
      )
    if not self.sample_dimension:
      raise ValueError("No active sampling coordinates")
    self.eef_names = list(raw["end_effectors"])
    if not self.eef_names or len(set(self.eef_names)) != len(self.eef_names):
      raise ValueError("At least one distinct end effector is required")
    self.eefs = []
    for name, spec in raw["end_effectors"].items():
      if isinstance(spec, str):
        spec = {"site": spec}
      if ("site" in spec) == ("body" in spec):
        raise ValueError(f"EEF {name} needs exactly one of site or body")
      if "site" in spec:
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spec["site"])
        if sid < 0:
          raise ValueError(f"Unknown site {spec['site']!r}")
        self.eefs.append(("site", sid, None, None))
      else:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, spec["body"])
        if bid < 0:
          raise ValueError(f"Unknown body {spec['body']!r}")
        offset = np.asarray(spec.get("position", [0.0, 0.0, 0.0]), float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
          raise ValueError(f"Invalid EEF offset for {name}")
        self.eefs.append(
          ("body", bid, offset, rotation(spec.get("quaternion", [1.0, 0.0, 0.0, 0.0])))
        )
    self.collision_check = bool(raw.get("collision_check", True))
    self.penetration_tolerance = float(raw.get("penetration_tolerance", 0.001))
    if not np.isfinite(self.penetration_tolerance) or self.penetration_tolerance < 0:
      raise ValueError("penetration_tolerance must be finite and nonnegative")
    self.workspace = raw.get("workspace_bounds", {})
    for name, bounds in self.workspace.items():
      b = np.asarray(bounds, float)
      if (
        name not in self.eef_names
        or b.shape != (2, 3)
        or not np.isfinite(b).all()
        or (b[0] >= b[1]).any()
      ):
        raise ValueError(f"Invalid workspace_bounds for {name}")
    normalized = {
      k: v for k, v in raw.items() if k not in ("model_path", "description", "build")
    }
    model_buffer = np.empty(mujoco.mj_sizeModel(m), dtype=np.uint8)
    mujoco.mj_saveModel(m, buffer=model_buffer)
    model_hash = hashlib.sha256(model_buffer.tobytes()).hexdigest()
    self.fingerprint = hashlib.sha256(
      (model_hash + json.dumps(normalized, sort_keys=True)).encode()
    ).hexdigest()
    self.manifest = dict(
      format="supermimic-ik-model-v1",
      model_sha256=model_hash,
      fingerprint=self.fingerprint,
      mujoco_version=mujoco.__version__,
      collision_enabled_geoms=int(
        np.count_nonzero(m.geom_contype | m.geom_conaffinity)
      ),
      collision_check_enabled=self.collision_check,
      nq=m.nq,
      nv=m.nv,
      frame="world",
      quaternion="wxyz",
      length_unit="m",
      angle_unit="rad",
      joint_names=list(self.scalar),
      ball_joint_names=list(self.ball),
      eef_names=self.eef_names,
      config=normalized,
      sampling_bounds={
        n: b.tolist() for n, b in zip(self.active_names, self.ranges, strict=True)
      },
      ball_sampling=dict(
        active_joints=self.active_ball_names,
        angular_radii_rad=self.ball_ranges,
        coordinates="local rotvec of R_neutral^-1 * R_joint",
        sampler="three-dimensional bounded cube projected to the radius ball and native cone",
        native_cone_radii_rad=self.ball_native_limits,
      ),
    )
    # Diagnose invalid neutral values, without requiring neutral to be collision-free.
    if not np.isfinite(self.neutral).all():
      raise ValueError("Neutral configuration is nonfinite")

  def sample(self, unit):
    unit = np.asarray(unit, float)
    if (
      unit.ndim != 2
      or unit.shape[1] != self.sample_dimension
      or not np.isfinite(unit).all()
      or ((unit < 0) | (unit > 1)).any()
    ):
      raise ValueError("Expected unit samples [N, sample_dimension] in [0, 1]")
    q = np.repeat(self.neutral[None], len(unit), axis=0)
    count = len(self.active_names)
    q[:, self.active_qpos] = (
      self.ranges[:, 0] + unit[:, :count] * np.diff(self.ranges, axis=1)[:, 0]
    )
    for name in self.active_ball_names:
      _, adr, _ = self.ball[name]
      radius = self.ball_ranges[name]
      vector = (2 * unit[:, count : count + 3] - 1) * radius
      vector *= np.minimum(
        1.0, radius / np.maximum(np.linalg.norm(vector, axis=1), 1e-12)
      )[:, None]
      if len(unit):
        q[:, adr : adr + 4] = self._project_ball(
          name, wxyz(self.ball_neutral[name] * Rotation.from_rotvec(vector))
        )
      count += 3
    if self.free_base is not None:
      adr = self.base_qadr
      q[:, adr : adr + 3] = self.base_bounds[0]
      for col in self.base_components:
        q[:, adr + col] += unit[:, count] * np.diff(self.base_bounds, axis=0)[0, col]
        count += 1
      yaw = np.full(len(q), self.yaw_bounds[0])
      if self.yaw_bounds[1] > self.yaw_bounds[0]:
        yaw += unit[:, count] * np.diff(self.yaw_bounds)[0]
      q[:, adr + 3 : adr + 7] = wxyz(
        Rotation.from_rotvec(np.column_stack([yaw * 0, yaw * 0, yaw]))
        * self.base_rotation
      )
    return q

  def _set(self, q, *, collision=False):
    q = np.asarray(q, float)
    if q.shape != (self.model.nq,) or not np.isfinite(q).all():
      raise ValueError(f"Expected finite qpos with shape ({self.model.nq},)")
    self.data.qpos[:] = q
    if collision:
      mujoco.mj_fwdPosition(self.model, self.data)
    else:
      mujoco.mj_kinematics(self.model, self.data)
      mujoco.mj_comPos(self.model, self.data)

  def fk(self, q):
    self._set(q)
    poses = []
    for kind, idx, offset, orient in self.eefs:
      if kind == "site":
        poses.append(
          np.r_[
            self.data.site_xpos[idx],
            wxyz(Rotation.from_matrix(self.data.site_xmat[idx].reshape(3, 3))),
          ]
        )
      else:
        rot = rotation(self.data.xquat[idx])
        poses.append(np.r_[self.data.xpos[idx] + rot.apply(offset), wxyz(rot * orient)])
    return np.asarray(poses)

  def jacobian(self, q):
    poses = self.fk(q)
    rows = []
    for e, (kind, idx, _, _) in enumerate(self.eefs):
      jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
      if kind == "site":
        mujoco.mj_jacSite(self.model, self.data, jp, jr, idx)
      else:
        mujoco.mj_jac(self.model, self.data, jp, jr, poses[e, :3], idx)
      rows.append(np.vstack([jp, jr]))
    return np.asarray(rows)

  def difference(self, q0, q1):
    delta = np.zeros(self.model.nv)
    mujoco.mj_differentiatePos(
      self.model, delta, 1.0, np.asarray(q0, float), np.asarray(q1, float)
    )
    return delta

  def _project_ball(self, name, quaternion):
    """Project one/batched orientations without subtracting quaternion entries.

    A nonidentity keyframe neutral can put the configured relative cone partly
    outside the native cone, which is centered on the MJCF identity. When
    needed, bisect the neutral-to-proposal geodesic to its first native boundary.
    The scaled relative rotvec remains inside the configured relative radius.
    """
    neutral = self.ball_neutral[name]
    vector = (neutral.inv() * rotation(quaternion)).as_rotvec()
    angle = np.linalg.norm(vector, axis=-1)
    vector *= np.minimum(1.0, self.ball_ranges[name] / np.maximum(angle, 1e-12))[
      ..., None
    ]
    candidate = neutral * Rotation.from_rotvec(vector)
    native = self.ball_native_limits[name]
    outside = candidate.magnitude() > native + 1e-12
    if np.any(outside):
      low, high = np.zeros_like(angle), np.ones_like(angle)
      for _ in range(42):
        middle = (low + high) / 2
        inside = (
          neutral * Rotation.from_rotvec(vector * middle[..., None])
        ).magnitude() <= native
        low = np.where(inside, middle, low)
        high = np.where(inside, high, middle)
      scale = np.where(outside, low, 1.0)
      candidate = neutral * Rotation.from_rotvec(vector * scale[..., None])
    return wxyz(candidate)

  def project(self, q):
    result = self.neutral.copy()
    result[self.active_qpos] = np.clip(
      np.asarray(q)[self.active_qpos], self.ranges[:, 0], self.ranges[:, 1]
    )
    for name in self.active_ball_names:
      _, a, _ = self.ball[name]
      result[a : a + 4] = self._project_ball(name, np.asarray(q)[a : a + 4])
    if self.free_base is not None:
      a = self.base_qadr
      result[a : a + 3] = np.clip(np.asarray(q)[a : a + 3], *self.base_bounds)
      rel = rotation(np.asarray(q)[a + 3 : a + 7]) * self.base_rotation.inv()
      yaw = np.clip(rel.as_euler("xyz")[2], *self.yaw_bounds)
      result[a + 3 : a + 7] = wxyz(
        Rotation.from_rotvec([0.0, 0.0, yaw]) * self.base_rotation
      )
    return result

  def interpolate(self, q0, q1, alpha):
    q = np.asarray(q0, float).copy()
    mujoco.mj_integratePos(self.model, q, self.difference(q0, q1), float(alpha))
    return q

  def valid(self, q):
    q = np.asarray(q, float)
    if q.shape != (self.model.nq,) or not np.isfinite(q).all():
      return False, "nonfinite_or_wrong_qpos_shape"
    for j in range(self.model.njnt):
      a, kind = int(self.model.jnt_qposadr[j]), self.model.jnt_type[j]
      if kind in (int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL)):
        s = a + 3 if kind == int(mujoco.mjtJoint.mjJNT_FREE) else a
        if abs(np.linalg.norm(q[s : s + 4]) - 1) > 1e-5:
          return False, "invalid_joint_quaternion"
        if (
          kind == int(mujoco.mjtJoint.mjJNT_BALL)
          and self.model.jnt_limited[j]
          and rotation(q[a : a + 4]).magnitude() > self.model.jnt_range[j, 1] + 1e-8
        ):
          return False, "native_ball_joint_limit"
      elif (
        self.model.jnt_limited[j]
        and not self.model.jnt_range[j, 0] - 1e-8
        <= q[a]
        <= self.model.jnt_range[j, 1] + 1e-8
      ):
        return False, "native_joint_limit"
    if np.linalg.norm(self.difference(q, self.project(q)), ord=np.inf) > 1e-6:
      return False, "locked_joint_or_sampling_bound"
    poses = self.fk(q)
    for name, bounds in self.workspace.items():
      p = poses[self.eef_names.index(name), :3]
      if ((p < bounds[0]) | (p > bounds[1])).any():
        return False, f"workspace_bound:{name}"
    if self.collision_check:
      self._set(q, collision=True)
      if any(c.dist < -self.penetration_tolerance for c in self.data.contact):
        return False, "penetrating_contact"
    return True, "ok"

  def refine(
    self,
    seed,
    target,
    position_mask,
    orientation_mask,
    *,
    position_tolerance=0.01,
    orientation_tolerance=np.pi / 90,
    max_iterations=80,
  ):
    target = np.asarray(target, float)
    pm, rm = np.asarray(position_mask, bool), np.asarray(orientation_mask, bool)
    if (
      target.shape != (len(self.eefs), 7)
      or pm.shape != (len(self.eefs),)
      or rm.shape != pm.shape
      or not (pm.any() or rm.any())
    ):
      raise ValueError("Invalid IK targets/masks")
    if (
      not np.isfinite(position_tolerance)
      or not np.isfinite(orientation_tolerance)
      or position_tolerance <= 0
      or orientation_tolerance <= 0
      or not isinstance(max_iterations, int)
      or max_iterations < 0
    ):
      raise ValueError("IK tolerances must be positive and iterations nonnegative")
    if not np.isfinite(target[pm, :3]).all() or not np.isfinite(target[rm, 3:]).all():
      raise ValueError("Constrained IK targets must be finite")
    # Fill missing entries only in a local copy; masks decide which rows constrain IK.
    clean = target.copy()
    clean[~pm, :3] = 0.0
    clean[~rm, 3:] = [1.0, 0.0, 0.0, 0.0]
    rotation(clean[:, 3:])
    q = self.project(seed)

    def residual(value):
      poses = self.fk(value)
      dp, dr = pose_error(poses, clean)
      return (
        np.r_[
          dp[pm].ravel() / position_tolerance, dr[rm].ravel() / orientation_tolerance
        ],
        dp,
        dr,
      )

    reason = "iteration_limit"
    for iteration in range(max_iterations + 1):
      error, dp, dr = residual(q)
      pe, re = np.linalg.norm(dp, axis=1), np.linalg.norm(dr, axis=1)
      good, why = self.valid(q)
      if (
        (pe[pm] <= position_tolerance).all()
        and (re[rm] <= orientation_tolerance).all()
        and good
      ):
        return q, dict(
          success=True,
          position_error_m=np.where(pm, pe, np.nan),
          orientation_error_rad=np.where(rm, re, np.nan),
          reason="ok",
          iterations=iteration,
        )
      if iteration == max_iterations:
        reason = why if not good else reason
        break
      jac = self.jacobian(q)
      j = np.vstack(
        [
          jac[pm, :3].reshape(-1, self.model.nv) / position_tolerance,
          jac[rm, 3:].reshape(-1, self.model.nv) / orientation_tolerance,
        ]
      )[:, self.active_dofs]
      delta = np.linalg.solve(
        j.T @ j + 0.05 * np.eye(len(self.active_dofs)), j.T @ error
      )
      delta *= min(1.0, 0.12 / max(1e-12, np.max(np.abs(delta))))
      improved = False
      for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
        velocity = np.zeros(self.model.nv)
        velocity[self.active_dofs] = delta * scale
        trial = q.copy()
        mujoco.mj_integratePos(self.model, trial, velocity, 1.0)
        trial = self.project(trial)
        if (
          np.dot(residual(trial)[0], residual(trial)[0]) < np.dot(error, error) - 1e-10
        ):
          q, improved = trial, True
          break
      if not improved:
        reason = "stalled_or_infeasible"
        break
    _, dp, dr = residual(q)
    return q, dict(
      success=False,
      position_error_m=np.where(pm, np.linalg.norm(dp, axis=1), np.nan),
      orientation_error_rad=np.where(rm, np.linalg.norm(dr, axis=1), np.nan),
      reason=reason,
      iterations=iteration,
    )

  def qpos_from_joints(self, joint_pos, joint_names, root_pos_w=None, root_quat_w=None):
    values = np.asarray(joint_pos, float)
    names = [str(x) for x in joint_names]
    if (
      values.ndim != 2 or values.shape[1] != len(names) or len(set(names)) != len(names)
    ):
      raise ValueError("joint_pos/joint_names shape or uniqueness mismatch")
    if set(names) != set(self.scalar):
      raise ValueError(
        f"joint_names must match the model exactly; missing={sorted(set(self.scalar) - set(names))}, unknown={sorted(set(names) - set(self.scalar))}"
      )
    q = np.repeat(self.neutral[None], len(values), axis=0)
    for column, name in enumerate(names):
      q[:, self.scalar[name][1]] = values[:, column]
    if self.free_joint is not None:
      if root_pos_w is None or root_quat_w is None:
        raise ValueError(
          "Floating-root joint trajectories need root_pos_w and root_quat_w"
        )
      a = int(self.model.jnt_qposadr[self.free_joint])
      pos, quat = np.asarray(root_pos_w, float), np.asarray(root_quat_w, float)
      if pos.shape != (len(q), 3) or quat.shape != (len(q), 4):
        raise ValueError("Root trajectory shapes do not match joint_pos")
      q[:, a : a + 3], q[:, a + 3 : a + 7] = pos, wxyz(rotation(quat))
    elif root_pos_w is not None or root_quat_w is not None:
      raise ValueError("This model has no floating root; cannot apply root pose fields")
    if not np.isfinite(q).all():
      raise ValueError("Nonfinite joint/root trajectory")
    return q
