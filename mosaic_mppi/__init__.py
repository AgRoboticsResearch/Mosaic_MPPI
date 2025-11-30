"""Mosaic MPPI Package

Focused subset of NeuPAN:
- MPPI sampling-based optimal control
- DUNE neural obstacle distance encoding
- Robot geometry (polygon / multipolygon / mosaic)
- Optional initial path generation
"""
from .controller.mppi_controller import MPPIController
from .robot.robot_config import RobotConfig
from .path.initial_path import InitialPath
from .dune.dune import DUNE
from .dune.obs_point_net import ObsPointNet

__all__ = ["MPPIController", "RobotConfig", "InitialPath", "DUNE", "ObsPointNet"]
