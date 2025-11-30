import torch
import numpy as np
from dataclasses import dataclass
from mosaic_mppi.utils import gen_inequal_from_vertex


@dataclass
class RobotConfig:
    name: str
    state_dim: int = 5  # [x, y, yaw, v, delta]
    control_dim: int = 2  # [a, d_delta]
    dt: float = 0.1
    wheelbase: float = 1.6
    max_speed: torch.Tensor = None  # [v_max, delta_max]
    max_accel: torch.Tensor = None  # [a_max, d_delta_max]
    vertices_list: list = None
    mosaic_unit_vertices: list = None

    def __post_init__(self):
        if self.max_speed is None:
            self.max_speed = torch.tensor([2.0, 0.55])
        if self.max_accel is None:
            self.max_accel = torch.tensor([1.0, 1.0])

        # Promote max tensors to shape (2,)
        self.max_speed = torch.as_tensor(self.max_speed, dtype=torch.float32).view(-1)
        self.max_accel = torch.as_tensor(self.max_accel, dtype=torch.float32).view(-1)

        # Mosaic footprint handling
        self.is_mosaic = True if self.vertices_list is not None else False
        self.num_of_polygons = len(self.vertices_list) if self.vertices_list else 0

        self.G_unit = None
        self.h_unit = None
        self.mosaic_ratios = None
        self.mosaic_translations = None

        if self.is_mosaic and self.mosaic_unit_vertices is not None:
            if len(self.mosaic_unit_vertices) == 0:
                self.mosaic_unit_vertices = [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]
            unit_vertices = np.asarray(self.mosaic_unit_vertices).T  # (2,4)
            self.G_unit, self.h_unit = gen_inequal_from_vertex(unit_vertices)

            square_vertices = np.stack(self.vertices_list, axis=0)  # (P, 4, 2)
            square_vertices = np.transpose(square_vertices, (0, 2, 1))  # (P, 2, 4)

            unit_center = np.mean(unit_vertices, axis=1, keepdims=True)
            unit_side = np.linalg.norm(unit_vertices[:, 1] - unit_vertices[:, 0])

            poly_center = np.mean(square_vertices, axis=2)
            trans_np = poly_center - unit_center.ravel()
            poly_side = np.linalg.norm(square_vertices[:, :, 1] - square_vertices[:, :, 0], axis=1)
            ratios_np = poly_side / unit_side

            self.mosaic_translations = torch.tensor(trans_np, dtype=torch.float32)  # (P,2)
            self.mosaic_ratios = torch.tensor(ratios_np, dtype=torch.float32).unsqueeze(-1)  # (P,1)
        else:
            self.is_mosaic = False
            self.num_of_polygons = 1
            self.G_unit, self.h_unit = None, None

        if self.is_mosaic and (self.G_unit is None or self.h_unit is None):
            self.is_mosaic = False
            self.num_of_polygons = 1

    def dynamics(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Ackermann kinematic model."""
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if action.ndim == 1:
            action = action.unsqueeze(0)

        dt = self.dt
        x, y, yaw, v, delta = state.unbind(-1)

        action_feas_min = torch.maximum(
            -self.max_accel * torch.ones_like(action),
            (-self.max_speed - state[..., 3:5]) / dt,
        )
        action_feas_max = torch.minimum(
            self.max_accel * torch.ones_like(action),
            (self.max_speed - state[..., 3:5]) / dt,
        )
        action_feas = torch.clamp(action, action_feas_min, action_feas_max)

        a, d_delta = action_feas.unbind(-1)
        v_next = v + a * dt
        delta_next = delta + d_delta * dt

        new_state = torch.stack(
            [
                x + v_next * torch.cos(yaw) * dt,
                y + v_next * torch.sin(yaw) * dt,
                yaw + v_next * torch.tan(delta_next) / self.wheelbase * dt,
                v_next,
                delta_next,
            ],
            dim=-1,
        )
        return new_state
