"""Offline task-space configuration libraries and trajectory completion.

No policy checkpoint, simulator control loop or robot SDK is started on import.
"""

__all__ = ["RobotModel", "ConfigurationLibrary", "build_library", "complete_trajectory"]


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
  if name == "complete_trajectory":
    from .trajectory import complete_trajectory

    return complete_trajectory
  raise AttributeError(name)
