"""Generate smooth joint input and wrist-only targets for the offline example."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "disable")

import argparse
from pathlib import Path

import numpy as np

from supermimic.ik_gen.kinematics import RobotModel


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--config", type=Path, default=Path(__file__).with_name("dual_arm.json")
  )
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--frames", type=int, default=61)
  parser.add_argument("--fps", type=float, default=30.0)
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args()
  if args.frames < 2 or not np.isfinite(args.fps) or args.fps <= 0:
    parser.error("Need --frames >= 2 and a finite positive --fps")
  robot = RobotModel(args.config)
  expected = [
    "waist_yaw",
    "left_shoulder_yaw",
    "left_shoulder_pitch",
    "left_elbow",
    "right_shoulder_yaw",
    "right_shoulder_pitch",
    "right_elbow",
  ]
  if set(expected) != set(robot.active_names) or not {"left", "right"} <= set(
    robot.eef_names
  ):
    parser.error("This generator requires the supplied dual_arm.json joint/EEF names")
  phase = np.linspace(0.0, 2.0 * np.pi, args.frames)
  qpos = np.repeat(robot.neutral[None], args.frames, axis=0)
  amplitudes = [0.04, 0.045, 0.04, 0.055, 0.045, 0.04, 0.055]
  offsets = [0.0, 0.4, 0.8, 1.2, 1.5, 1.9, 2.3]
  for name, amplitude, offset in zip(expected, amplitudes, offsets, strict=True):
    adr = robot.scalar[name][1]
    qpos[:, adr] += amplitude * (np.sin(phase + offset) - np.sin(offset))
  for frame, q in enumerate(qpos):
    okay, reason = robot.valid(q)
    if not okay:
      raise ValueError(f"Generated invalid configuration at frame {frame}: {reason}")
  all_poses = np.asarray([robot.fk(q) for q in qpos])
  wrist_indices = [robot.eef_names.index(name) for name in ["left", "right"]]
  wrist_targets = all_poses[:, wrist_indices].copy()
  wrist_targets[..., 3:] = np.nan
  time_s = np.arange(args.frames, dtype=float) / args.fps
  output = args.output.expanduser()
  filenames = ["joints.npz", "eef_input.npz", "left_only.npz", "initial_qpos.npy"]
  if not args.force and any((output / name).exists() for name in filenames):
    parser.error(
      "Output already contains demo files; choose another directory or pass --force"
    )
  output.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(output / "joints.npz", qpos=qpos, time_s=time_s)
  conventions = {
    "pose_mode": np.asarray("absolute"),
    "coordinate_frame": np.asarray("world"),
    "quaternion_order": np.asarray("wxyz"),
  }
  np.savez_compressed(
    output / "eef_input.npz",
    eef_names=np.asarray(["left", "right"]),
    eef_poses=wrist_targets,
    time_s=time_s,
    **conventions,
  )
  np.savez_compressed(
    output / "left_only.npz",
    eef_names=np.asarray(["left"]),
    eef_poses=wrist_targets[:, :1],
    time_s=time_s,
    **conventions,
  )
  np.save(output / "initial_qpos.npy", qpos[0], allow_pickle=False)
  print(f"Wrote {args.frames} frames at {args.fps:g} Hz to {output.resolve()}")
  print(
    "EEF inputs constrain wrist positions only; chest and omitted EEFs are completed by FK."
  )


if __name__ == "__main__":
  main()
