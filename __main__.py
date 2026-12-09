"""Command line entry point for offline IK library construction/completion."""

from __future__ import annotations

import os

# This program only needs kinematics. Avoid initializing an EGL renderer.
os.environ.setdefault("MUJOCO_GL", "disable")

import argparse
import json
import sys
import tempfile
from pathlib import Path


def _parser():
  parser = argparse.ArgumentParser(
    description="Build a finite whole-body configuration library and complete EEF trajectories."
  )
  commands = parser.add_subparsers(dest="command", required=True)
  inspect = commands.add_parser(
    "inspect", help="Inspect model names and neutral EEF poses"
  )
  inspect.add_argument("--config", required=True, type=Path)

  build = commands.add_parser("build", help="Build an offline configuration library")
  build.add_argument("--config", required=True, type=Path)
  build.add_argument("--output", required=True, type=Path)
  build.add_argument(
    "--samples",
    type=int,
    default=200000,
    help="Requested retained configurations, not sampling attempts (default: 200000)",
  )
  build.add_argument(
    "--max-attempts", type=int, help="Sampling budget; default: 20 times --samples"
  )
  build.add_argument("--voxel-size", type=float, default=0.05, metavar="METRES")
  build.add_argument("--max-per-cell", type=int, default=8)
  build.add_argument("--min-joint-distance", type=float, default=0.05)
  build.add_argument("--seed", type=int, default=0)
  build.add_argument("--overwrite", action="store_true", help="Replace an existing output")

  complete = commands.add_parser(
    "complete", help="Complete an existing joint or partial EEF trajectory"
  )
  complete.add_argument("--config", required=True, type=Path)
  complete.add_argument(
    "--trajectory",
    required=True,
    type=Path,
    help="One NPZ, a named-joint motion directory, or a folder of complete NPZ trajectories",
  )
  complete.add_argument(
    "--library",
    type=Path,
    help="Required for EEF-only input; optional for joint/FK input",
  )
  complete.add_argument(
    "--output",
    required=True,
    type=Path,
    help="Output NPZ for one trajectory, or output folder for a trajectory folder",
  )
  complete.add_argument(
    "--clip", type=int, help="Zero-based clip index for a motion directory"
  )
  complete.add_argument("--candidates", type=int, default=8)
  complete.add_argument("--retrieval-count", type=int, default=32)
  complete.add_argument(
    "--position-tolerance", type=float, default=0.01, metavar="METRES"
  )
  complete.add_argument(
    "--orientation-tolerance-deg", type=float, default=2.0, metavar="DEGREES"
  )
  complete.add_argument(
    "--max-velocity",
    type=float,
    help="Positive scalar limit for every tangent DOF (rad/s or m/s)",
  )
  complete.add_argument(
    "--max-acceleration",
    type=float,
    help="Positive scalar limit for every tangent DOF (rad/s^2 or m/s^2)",
  )
  complete.add_argument(
    "--edge-substeps",
    type=int,
    default=3,
    help="Number of interior checks per inter-frame segment (default: 3)",
  )
  complete.add_argument(
    "--initial-qpos",
    type=Path,
    help="A .npy nq-vector fixing frame zero; must already satisfy its targets",
  )
  complete.add_argument(
    "--overwrite", action="store_true", help="Replace an existing output"
  )

  convert = commands.add_parser(
    "trans",
    help="Convert relative-pose HDF5 episodes into search NPZ trajectories",
  )
  convert.add_argument(
    "--input",
    required=True,
    type=Path,
    help="One .h5 episode, or a directory of .h5 episodes",
  )
  convert.add_argument(
    "--keys",
    required=True,
    nargs="+",
    help="HDF5 pose datasets, for example: --keys left_pose right_pose",
  )
  convert.add_argument(
    "--output",
    type=Path,
    help="Output .npz for one file, or a directory for a folder of episodes",
  )
  convert.add_argument("--force", action="store_true", help="Replace an existing output")
  convert.add_argument(
    "--threshold-cm",
    type=float,
    default=None,
    help="Smooth a step, and one frame on either side, when distance or angle exceeds this",
  )
  convert.add_argument(
    "--rotation-deg",
    type=float,
    default=None,
    help="Smooth a step, and one frame on either side, when distance or angle exceeds this",
  )
  return parser


def _json_default(value):
  if isinstance(value, Path):
    return str(value)
  if hasattr(value, "tolist"):
    return value.tolist()
  raise TypeError(f"Cannot encode {type(value).__name__} as JSON")


def _print_json(value):
  print(
    json.dumps(
      value, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default
    ),
    flush=True,
  )


def _output_path(output, inputs, force):
  output = output.expanduser().resolve()
  if output.suffix.lower() != ".npz":
    raise ValueError("--output must end in .npz")
  for name, path in inputs.items():
    if path is not None and path.expanduser().resolve() == output:
      raise ValueError(f"--output must differ from {name}: {output}")
  if output.exists() and not force:
    raise FileExistsError(f"Refusing to overwrite: {output}; pass --overwrite explicitly")
  return output


def _save_result(output, result, force):
  import numpy as np

  arrays = {name: np.asarray(value) for name, value in result.items()}
  unsafe = [name for name, value in arrays.items() if value.dtype.hasobject]
  if unsafe:
    raise ValueError(f"Output contains unsupported object arrays: {unsafe}")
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
    if force:
      os.replace(temporary, output)
    else:
      # Publish without replacing a file created by another process meanwhile.
      os.link(temporary, output)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)


def _complete_directory(args, complete):
  import numpy as np

  from .trajectory import load_trajectory

  source = args.trajectory.expanduser().resolve()
  output = args.output.expanduser().resolve()
  if args.clip is not None:
    raise ValueError("--clip applies only to a named-joint motion directory")
  if source == output or source in output.parents or output in source.parents:
    raise ValueError("Input and output trajectory directories must be separate")
  if output.exists() and not output.is_dir():
    raise ValueError("Directory input requires an output directory")
  inputs = sorted(source.rglob("*.npz"))
  if not inputs:
    raise ValueError(f"No NPZ trajectories found in: {source}")
  outputs = [
    _output_path(
      output / path.relative_to(source),
      {
        "--config": args.config,
        "--trajectory": path,
        "--library": args.library,
        "--initial-qpos": args.initial_qpos,
      },
      args.overwrite,
    )
    for path in inputs
  ]
  succeeded, failures = 0, []
  for path, destination in zip(inputs, outputs, strict=True):
    try:
      trajectory = load_trajectory(path)
      source_info = json.loads(str(trajectory.get("metadata_json", "{}")))
      source_id = next(
        (
          str(np.asarray(value).item())
          for key in ("pipeline_source_id", "source_id")
          if (value := trajectory.get(key, source_info.get(key))) is not None
        ),
        path.relative_to(source).with_suffix("").as_posix(),
      )
      result = complete(trajectory)
      info = json.loads(result["metadata_json"].item())
      info.update(
        source_id=source_id,
        pipeline_source_id=source_id,
        source_trajectory=str(path),
        whole_trajectory=True,
      )
      result["metadata_json"] = np.asarray(json.dumps(info, allow_nan=False))
      _save_result(destination, result, args.overwrite)
      succeeded += 1
      _print_json(
        {
          "input": path,
          "output": destination,
          "source_id": source_id,
          "status": "completed",
        }
      )
    except (KeyError, ValueError, RuntimeError, OSError, ImportError) as error:
      failure = {"input": path, "error_type": type(error).__name__, "error": str(error)}
      failures.append(failure)
      _print_json(dict(failure, status="failed"))
  _print_json(
    {
      "status": "completed" if not failures else "failed",
      "input_directory": source,
      "output_directory": output,
      "total": len(inputs),
      "succeeded": succeeded,
      "failed": len(failures),
      "failures": failures,
    }
  )
  return 2 if failures else 0


def _run(args):
  import numpy as np

  from .kinematics import RobotModel

  robot = RobotModel(args.config.expanduser())
  if args.command == "inspect":
    okay, reason = robot.valid(robot.neutral)
    _print_json(
      {
        "model": robot.manifest,
        "neutral_qpos": robot.neutral,
        "neutral_eef_poses": robot.fk(robot.neutral),
        "neutral_valid": okay,
        "neutral_validity_reason": reason,
      }
    )
    return 0
  if args.command == "build":
    from .library import build_library

    output = _output_path(args.output, {"--config": args.config}, args.overwrite)
    metadata = build_library(
      robot,
      output,
      samples=args.samples,
      seed=args.seed,
      max_attempts=args.max_attempts,
      voxel_size=args.voxel_size,
      max_per_cell=args.max_per_cell,
      min_joint_distance=args.min_joint_distance,
      progress=lambda event: print(json.dumps(event, allow_nan=False), flush=True),
      force=args.overwrite,
    )
    _print_json({"output": output, "metadata": metadata})
    if not metadata["target_reached"]:
      print(
        f"Partial library saved: {metadata['kept']}/{metadata['requested_samples']} "
        "retained configurations. Increase --max-attempts or review sampling/voxel bounds.",
        file=sys.stderr,
      )
      return 3
    return 0

  from .library import ConfigurationLibrary
  from .trajectory import complete_trajectory, load_trajectory

  library = (
    ConfigurationLibrary.load(args.library.expanduser(), robot)
    if args.library is not None
    else None
  )
  initial = None
  if args.initial_qpos is not None:
    if args.initial_qpos.suffix.lower() != ".npy":
      raise ValueError("--initial-qpos must be a .npy vector, not a trajectory archive")
    initial = np.load(args.initial_qpos.expanduser(), allow_pickle=False)
  def complete(trajectory):
    return complete_trajectory(
      robot,
      trajectory,
      library,
      candidates=args.candidates,
      retrieval_count=args.retrieval_count,
      position_tolerance=args.position_tolerance,
      orientation_tolerance=np.deg2rad(args.orientation_tolerance_deg),
      max_velocity=args.max_velocity,
      max_acceleration=args.max_acceleration,
      edge_substeps=args.edge_substeps,
      initial_qpos=initial,
    )

  trajectory_path = args.trajectory.expanduser()
  if trajectory_path.is_dir() and not any(
    (trajectory_path / name).exists() for name in ("joint_names.json", "joint_pos.npy")
  ):
    return _complete_directory(args, complete)
  output = _output_path(
    args.output,
    {
      "--config": args.config,
      "--trajectory": args.trajectory,
      "--library": args.library,
      "--initial-qpos": args.initial_qpos,
    },
    args.overwrite,
  )
  trajectory = load_trajectory(trajectory_path, clip=args.clip)
  result = complete(trajectory)
  _save_result(output, result, args.overwrite)
  report = {"output": output, "metadata": json.loads(result["metadata_json"].item())}
  for source, destination, scale in [
    ("position_error_m", "maximum_constrained_position_error_m", 1.0),
    (
      "orientation_error_rad",
      "maximum_constrained_orientation_error_deg",
      180.0 / np.pi,
    ),
  ]:
    values = result[source]
    report[destination] = (
      float(np.nanmax(values) * scale) if np.isfinite(values).any() else None
    )
  _print_json(report)
  return 0


def _trans_report_path(args):
  output = None if args.output is None else args.output.expanduser()
  if output is not None and output.suffix.lower() == ".npz":
    return None
  directory = output if output is not None else args.input.expanduser()
  if directory.is_file():
    directory = directory.parent
  return directory / "trans_report.json"


def _run_trans(args):
  from .trans import trans

  written, failures, skipped = trans(
    args.input,
    args.keys,
    args.output,
    force=args.force,
    threshold_cm=args.threshold_cm,
    rotation_deg=args.rotation_deg,
  )
  report = {
    "status": "converted" if not failures else "completed_with_failures",
    "total": len(written) + len(failures) + len(skipped),
    "succeeded": len(written),
    "skipped": len(skipped),
    "failed": len(failures),
    "failures": failures,
  }
  report_path = _trans_report_path(args)
  if report_path is not None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report["report"] = str(report_path.resolve())
    report_path.write_text(
      json.dumps(report, ensure_ascii=False, indent=2, default=_json_default) + "\n",
      encoding="utf-8",
    )
  _print_json(report)
  if failures:
    print(
      f"ik_gen: {len(failures)} episode(s) failed and were skipped; "
      f"{len(written)} written, {len(skipped)} already present.",
      file=sys.stderr,
    )
  return 2 if failures else 0


def main(argv=None):
  args = _parser().parse_args(argv)
  try:
    if args.command == "trans":
      return _run_trans(args)
    return _run(args)
  except KeyboardInterrupt:
    print("Interrupted; no incomplete result was published.", file=sys.stderr)
    return 130
  except KeyError as error:
    print(
      f"ik_gen: missing required configuration/trajectory field: {error}",
      file=sys.stderr,
    )
    return 2
  except (ValueError, RuntimeError, OSError, ImportError) as error:
    print(f"ik_gen: {error}", file=sys.stderr)
    return 2


if __name__ == "__main__":
  sys.exit(main())
