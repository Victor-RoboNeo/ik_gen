"""Offline task-space configuration libraries and trajectory completion.

No policy checkpoint, simulator control loop or robot SDK is started on import.
"""

__all__ = [
  "RobotModel", "ConfigurationLibrary", "build_library", "complete_trajectory",
  "normalize_eef_trajectory", "trans",
]


def __getattr__(name):
  if name == "RobotModel":
    from .kinematics import RobotModel

    return RobotModel
  if name in ("ConfigurationLibrary", "build_library"):
    from .library import ConfigurationLibrary, build_library

    return {
      "ConfigurationLibrary": ConfigurationLibrary,
      "build_library": build_library,
    }[name]
  if name in ("complete_trajectory", "normalize_eef_trajectory"):
    from .trajectory import complete_trajectory, normalize_eef_trajectory

    return {
      "complete_trajectory": complete_trajectory,
      "normalize_eef_trajectory": normalize_eef_trajectory,
    }[name]
  if name == "trans":
    from .trans import trans

    return trans
  raise AttributeError(name)
