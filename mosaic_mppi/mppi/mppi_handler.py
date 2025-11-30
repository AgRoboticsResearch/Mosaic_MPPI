from typing import Optional, Union
from dataclasses import dataclass

import torch
import numpy as np

from mosaic_mppi.mppi.mppi import MPPI
from mosaic_mppi.pan.pan_lite import PanLite
from mosaic_mppi.utils import downsample_decimation
from mosaic_mppi.path.reference_path import ReferencePath


@dataclass
class RobotParams:
    kinematics: str = "acker"
    nx: int = 5
    dt: float = 0.1

    L: Optional[float] = 1.6
    wheelbase: Optional[float] = 1.6  # Alias for L (used by ReferencePath)
    max_u: torch.Tensor = torch.tensor([1.0, 1.0])
    max_du: torch.Tensor = torch.tensor([1.0, 1.0])
    max_speed: Optional[torch.Tensor] = None  # For ReferencePath compatibility

    is_multipolygon: bool = False
    num_of_polygons: int = 1

    is_mosaic: bool = False
    mosaic_ratios: Optional[torch.Tensor] = None
    mosaic_translations: Optional[torch.Tensor] = None


def normalize_with_minmax(x):
    min_val, max_val = torch.aminmax(x)
    return (x - min_val) / (max_val - min_val + 1e-8)


def normalize_with_median(x, eps=1e-8):
    med = x.median(dim=-1, keepdim=True).values
    mad = (x - med).abs().median(dim=-1, keepdim=True).values
    return (x - med) / (mad + eps)


class MPPIHandler:
    def __init__(
        self,
        robot,
        receding: int = 30,
        step_time: float = 0.1,
        ref_speed: float = 4.0,
        num_samples: int = 400,
        noise_sigma: list = [0.5, 0.5],
        lambda_: float = 0.1,
        max_obs_num: int = 10,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
        collision_threshold: float = 0.1,
        arrival_position_threshold: float = 0.2,
        arrival_yaw_threshold: float = 0.1,
        **kwargs,
    ) -> None:

        self.device = device
        self.dtype = dtype

        # MPPI parameters
        self.receding = receding
        self.dt = step_time
        self.ref_speed = torch.tensor(ref_speed, dtype=self.dtype, device=self.device)
        self.num_samples = num_samples
        self.noise_sigma = torch.diag(
            torch.tensor(noise_sigma, dtype=self.dtype, device=self.device)
        )
        self.lambda_ = lambda_

        # Cost
        self.goal = torch.tensor([0, 0, 0], dtype=self.dtype, device=self.device)
        self.max_obs_num = max_obs_num

        # Info tracking thresholds
        self.collision_threshold = collision_threshold
        self.arrival_position_threshold = arrival_position_threshold
        self.arrival_yaw_threshold = arrival_yaw_threshold
        
        # Runtime info
        self.min_distance = None
        self.goal_distance = None
        self.goal_yaw_error = None

        # Robot parameters
        self.robot_params = RobotParams(
            kinematics="acker",
            nx=5,
            dt=step_time,
            L=robot.wheelbase,
            wheelbase=robot.wheelbase,
            max_u=torch.as_tensor(robot.max_speed, dtype=self.dtype, device=self.device),
            max_du=torch.as_tensor(robot.max_accel, dtype=self.dtype, device=self.device),
            max_speed=torch.as_tensor(robot.max_speed, dtype=self.dtype, device=self.device),
            is_multipolygon=robot.is_mosaic,
            num_of_polygons=robot.num_of_polygons,
            is_mosaic=robot.is_mosaic,
        )

        if robot.is_mosaic:
            self.robot_params.mosaic_ratios = robot.mosaic_ratios.to(
                dtype=self.dtype, device=self.device
            )
            self.robot_params.mosaic_translations = robot.mosaic_translations.to(
                dtype=self.dtype, device=self.device
            )

        # PAN-lite
        self.pan: Optional[PanLite] = None
        self.obs_points = None
        self.mppi_obs_points = None
        
        # Reference path for trajectory tracking (from neupan)
        self.ref_path: Optional[ReferencePath] = None
        self.use_ref_path = False

        # MPPI controller
        self.state = None
        self.build_controller()

        self.hyperparameters = {
            "gamma": 0.98,
            "r_gate": 10.0,
            "pos_tol": 0.2,
            "yaw_tol": 0.1,
            "d_safe": 2.0,
            "beta": 1.0,
            "w_ref_traj": 0.5,  # Weight for reference trajectory tracking
            "q_s": torch.tensor([1.0, 1.0, 0.5], dtype=dtype, device=device),  # State tracking weights
        }

    def set_pan(self, pan: PanLite):
        self.pan = pan
    
    def set_reference_path(
        self,
        start: Union[np.ndarray, list],
        goal: Union[np.ndarray, list],
        curve_style: str = "line"
    ):
        """
        Set reference path for trajectory tracking cost (NRMP interface).
        
        Args:
            start: [x, y, yaw] starting pose
            goal: [x, y, yaw] goal pose  
            curve_style: "line", "dubins", "reeds_shepp"
        """
        if self.ref_path is None:
            self.ref_path = ReferencePath(
                receding=self.receding,
                step_time=self.dt,
                ref_speed=float(self.ref_speed),
                robot=self.robot_params,
                curve_style=curve_style,
            )
        
        self.ref_path.set_path_from_points(start, goal)
        self.use_ref_path = True
    
    def disable_reference_path(self):
        """Disable reference path tracking."""
        self.use_ref_path = False

    def update_goal(self, goal: Union[torch.Tensor, list, np.ndarray]):
        if isinstance(goal, list):
            self.goal = torch.tensor(goal, dtype=self.dtype, device=self.device)
        elif isinstance(goal, np.ndarray):
            self.goal = torch.from_numpy(goal).type(self.dtype).to(self.device)
        elif isinstance(goal, torch.Tensor):
            self.goal = goal.type(self.dtype).to(self.device)
        else:
            raise ValueError(f"Goal must be a list, numpy array, or torch tensor")

        # Ensure goal is (3, 1) shape for consistency
        self.goal = self.goal.flatten()[:3]  # Get first 3 elements as 1D
        self.goal = self.goal.unsqueeze(1)  # Convert to (3, 1)

    def ackermann_model(self, state: torch.Tensor, action: torch.Tensor, params: RobotParams):
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if action.ndim == 1:
            action = action.unsqueeze(0)

        dt = params.dt
        x, y, yaw, v, delta = state.unbind(-1)

        action_feas_min = torch.maximum(
            -params.max_du * torch.ones_like(action),
            (-params.max_u - state[:, 3:5]) / dt,
        )
        action_feas_max = torch.minimum(
            params.max_du * torch.ones_like(action),
            (params.max_u - state[:, 3:5]) / dt
        )
        action_feas = torch.clamp(action, action_feas_min, action_feas_max)

        a, d_delta = action_feas.unbind(-1)
        v_next = v + a * dt
        delta_next = delta + d_delta * dt

        new_state = torch.stack([
            x + v_next * torch.cos(yaw) * dt,
            y + v_next * torch.sin(yaw) * dt,
            yaw + v_next * torch.tan(delta_next) / params.L * dt,
            v_next,
            delta_next,
        ], dim=-1)
        return new_state

    def dynamics(self, state: torch.Tensor, action: torch.Tensor, t: int = None):
        return self.ackermann_model(state, action, self.robot_params)

    def running_cost(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        t: Optional[torch.Tensor] = None,
    ):
        """
        state: (M, K, T, nx)
        action: (M, K, T, 2)
        """
        M, K, T, nx = state.shape
        eps = 1e-8

        # Hyperparameters
        gamma = self.hyperparameters.get("gamma", 0.98)
        map_scale = self.hyperparameters.get("map_scale", 30.0)
        r_gate = self.hyperparameters.get("r_gate", 10.0)
        d_safe = self.hyperparameters.get("d_safe", 2.0)
        pos_tol = self.hyperparameters.get("pos_tol", 0.2)
        yaw_tol = self.hyperparameters.get("yaw_tol", 0.1)
        early_R = self.hyperparameters.get("early_R", 500.0)

        inv_U2 = 1.0 / (self.robot_params.max_du**2)
        inv_scale2 = 1.0 / (map_scale**2)
        inv_pi2 = 1.0 / (torch.pi**2)
        inv_v = 1.0 / self.ref_speed
        inv_v2 = inv_v**2

        td = (gamma ** torch.arange(T, device=self.device)).view(1, 1, T)

        control_cost = (action**2 * inv_U2).sum(dim=-1)

        goal_vec = self.goal[0:2, 0].view(1, 1, 1, 2) - state[..., 0:2]
        r2 = (goal_vec**2).sum(dim=-1)
        dr2 = r2.diff(dim=-1, prepend=r2[..., :1])
        progress_cost = torch.nn.functional.relu(dr2) * inv_scale2

        gate = torch.exp(-r2 / (2 * (r_gate**2)))
        yaw_err = (state[..., 2] - self.goal[2, 0] + torch.pi) % (
            2 * torch.pi
        ) - torch.pi
        goal_yaw_cost = gate * (yaw_err**2) * inv_pi2

        inv_r = torch.rsqrt(r2 + eps)
        unit_dir = goal_vec * inv_r.unsqueeze(-1)
        fwd = torch.stack(
            [torch.cos(state[..., 2]), torch.sin(state[..., 2])], dim=-1
        )
        v_toward = state[..., 3] * (fwd * unit_dir).sum(dim=-1)
        speed_toward_goal_cost = -v_toward * inv_v

        ref_speed_cost = (1.0 - gate) * (state[..., 3] - self.ref_speed) ** 2 * inv_v2

        # Reference trajectory tracking cost (NRMP interface: C0_cost)
        ref_traj_cost = torch.zeros_like(control_cost)
        if self.use_ref_path and self.ref_path is not None:
            # Use first sample's first timestep as current state for reference generation
            current_state = self.state  # (5, 1) or (5,)
            
            # Generate placeholder velocity for reference trajectory
            # Using average velocity from rollouts
            avg_vel = state[:, :, :, 3:5].mean(dim=(0, 1)).T  # (2, T)
            avg_vel_np = avg_vel.cpu().numpy()
            
            # Get reference using NRMP interface
            nom_s, nom_u, ref_s, ref_us = self.ref_path.generate_nom_ref_state(
                current_state.cpu().numpy() if isinstance(current_state, torch.Tensor) else current_state,
                avg_vel_np,
                float(self.ref_speed)
            )
            # nom_s: (3, T+1), ref_s: (3, T+1), ref_us: (T,)
            
            # Convert to tensors
            ref_s_torch = torch.from_numpy(ref_s).float().to(self.device)  # (3, T+1)
            
            # Use ref_s[:, 1:] to match timesteps (skip initial state)
            ref_traj = ref_s_torch[:, 1:].T  # (T, 3)
            ref_traj = ref_traj.view(1, 1, T, 3)  # Broadcast to (1, 1, T, 3)
            
            # Tracking error: state[:, :, :, :3] - ref_traj
            # state[..., :3] is (M, K, T, 3)
            state_error = state[..., :3] - ref_traj  # (M, K, T, 3)
            
            # Apply NRMP-style weights: sum_squares(q_s * (state - ref_s))
            q_s = self.hyperparameters.get("q_s", torch.ones(3, device=self.device))
            weighted_error = state_error * q_s.view(1, 1, 1, 3)
            
            # Sum of squared errors
            ref_traj_cost = (weighted_error ** 2).sum(dim=-1)  # (M, K, T)

        # Collision cost
        collision_cost = torch.zeros_like(control_cost)
        if self.obs_points is not None and self.obs_points.numel() > 0:
            states_flat = state.view(M * K * T, nx)
            distance_b = self.pan_forward(states_flat[:, :3].T, self.obs_points)
            
            if distance_b is not None:
                B = self.robot_params.num_of_polygons
                all_distances = distance_b.view(M, K, T, B, -1).reshape(M, K, T, -1)

                if B > 1:
                    topk_distance, _ = torch.topk(
                        all_distances,
                        min(self.max_obs_num, all_distances.shape[-1]),
                        dim=-1,
                        largest=False,
                    )
                else:
                    topk_distance = all_distances[..., : min(self.max_obs_num, all_distances.shape[-1])]

                collision_penalty = torch.nn.functional.softplus(
                    d_safe - topk_distance
                )
                collision_cost = collision_penalty.mean(dim=-1)

        at_goal = (r2 < (pos_tol**2)) & (yaw_err.abs() < yaw_tol)
        reached_cumsum = at_goal.cumsum(dim=-1).clamp_max_(1)
        first_mask = at_goal & (reached_cumsum == 1)
        term_bonus = -early_R * first_mask.float()
        is_last = torch.zeros_like(r2)
        is_last[..., -1] = 1.0
        term_pose_cost = is_last * (3.0 * r2 * inv_scale2 + 2.0 * yaw_err**2 * inv_pi2)

        w_control = 0.01
        w_goal_abs = 0.25
        w_progress = 1.0
        w_yaw = 1.0
        w_speed_toward = 0.35
        w_ref_speed = 0.1
        w_collision = 1.0
        w_term_funnel = 1.0
        w_ref_traj = self.hyperparameters.get("w_ref_traj", 0.5)

        per_step = (
            w_control * control_cost
            + w_goal_abs * r2 * inv_scale2
            + w_progress * progress_cost
            + w_yaw * goal_yaw_cost
            + w_speed_toward * speed_toward_goal_cost
            + w_ref_speed * ref_speed_cost
            + w_collision * collision_cost
            + w_term_funnel * term_pose_cost
            + w_ref_traj * ref_traj_cost  # Add reference trajectory tracking cost
        )

        cost = (per_step + term_bonus) * td
        return cost

    def build_controller(self):
        self.controller = MPPI(
            dynamics=self.dynamics,
            running_cost=self.running_cost,
            nx=self.robot_params.nx,
            noise_sigma=self.noise_sigma,
            num_samples=self.num_samples,
            horizon=self.receding,
            device=self.device,
            terminal_state_cost=None,
            lambda_=self.lambda_,
            u_min=-self.robot_params.max_du,
            u_max=self.robot_params.max_du,
            step_dependent_dynamics=False,
        )

    def pan_forward(
        self, nom_s: torch.Tensor, obs_points: Optional[torch.Tensor] = None
    ):
        if obs_points is None:
            return None
        distance_b = self.dune_batch_forward(nom_s, obs_points)
        return distance_b

    def dune_batch_forward(
        self, nom_s: torch.Tensor, obs_points: Optional[torch.Tensor] = None
    ):
        if obs_points is None:
            return None
        
        # Generate point flow for all states
        point_flow_b, R_b, obs_points_b = self.generate_point_flow(nom_s, obs_points)
        
        # Compute distances using DUNE
        if self.robot_params.is_mosaic:
            distance = self.pan.dune_layer.batch_forward_fast(point_flow_b, R_b, obs_points_b)
            N = nom_s.shape[1]
            B = self.robot_params.num_of_polygons
            ratios = self.robot_params.mosaic_ratios.to(self.device)
            distance_b = distance.view(N, B, -1) * ratios.view(1, B, 1)
        else:
            distance = self.pan.dune_layer.batch_forward_fast(point_flow_b, R_b, obs_points_b)
            distance_b = distance.unsqueeze(1)  # (N, 1, P)
        
        return distance_b

    def generate_point_flow(self, nom_s: torch.Tensor, obs_points: torch.Tensor):
        # Downsample if needed (works with tensors directly now)
        if obs_points.shape[1] > self.pan.dune_max_num:
            obs_points = downsample_decimation(obs_points, self.pan.dune_max_num)

        if self.robot_params.is_mosaic:
            point_flow_b, R_b, obs_points_b = self.generate_point_flow_mosaic(nom_s, obs_points)
        else:
            point_flow_b, R_b = self.batch_state_transform(nom_s, obs_points)
            obs_points_b = obs_points.unsqueeze(0).expand(nom_s.shape[1], -1, -1)

        return point_flow_b, R_b, obs_points_b

    def batch_state_transform(self, states: torch.Tensor, obs_points: torch.Tensor):
        N = states.shape[1]
        trans = states[:2, :].T
        theta = states[2, :]
        c, s = torch.cos(theta), torch.sin(theta)
        R = torch.stack(
            (torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2
        )
        obs_points_b = obs_points.unsqueeze(0).expand(N, -1, -1)
        trans_b = trans.unsqueeze(-1)
        p0_b = R.transpose(1, 2) @ (obs_points_b - trans_b)
        return p0_b, R

    def generate_point_flow_mosaic(self, nom_s: torch.Tensor, obs_points: torch.Tensor):
        ratios = self.robot_params.mosaic_ratios
        translations = self.robot_params.mosaic_translations

        B = self.robot_params.num_of_polygons
        N = nom_s.shape[1]

        nom_s_b = nom_s.unsqueeze(0).expand(B, -1, -1).clone()
        nom_s_b[:, :2, :] += translations.view(B, 2, 1)
        scaled_nom_s_b = nom_s_b.clone()
        scaled_nom_s_b[:, :2, :] /= ratios.view(B, 1, 1)

        scaled_obs_b = obs_points.unsqueeze(0).expand(B, -1, -1).clone()
        scaled_obs_b[:, :2, :] /= ratios.view(B, 1, 1)

        point_flow_b, _, obs_points_b = self.generate_point_flow_batched(
            scaled_nom_s_b, scaled_obs_b
        )  # (N, B, 2, P)

        # Reshape from (N, B, 2, P) to (N*B, 2, P) - CRITICAL: maintain N*B order, not B*N!
        point_flow_b = point_flow_b.reshape(N * B, 2, -1)
        obs_points_b = obs_points_b.reshape(N * B, 2, -1)

        # Compute R_b directly from nom_s to avoid duplicates
        R_base_b = self.compute_R_b(nom_s)  # (N, 2, 2)
        R_b = R_base_b.unsqueeze(1).expand(N, B, -1, -1).reshape(N * B, 2, 2)

        return point_flow_b, R_b, obs_points_b

    def generate_point_flow_batched(self, nom_s: torch.Tensor, obs_points: torch.Tensor):
        """
        Args:
            nom_s: (B, 3, N)
            obs_points: (B, 2, P)

        Returns:
            point_flow_b: (N, B, 2, P)
            R_b: (N, B, 2, 2)
            obs_points_b: (N, B, 2, P)
        """
        if nom_s.dim() != 3:
            raise ValueError("nom_s must have shape (B, 3, N)")
        if obs_points.dim() != 3:
            raise ValueError("obs_points must have shape (B, 2, P)")

        N = nom_s.shape[2]

        nom_perm = nom_s.permute(2, 0, 1).contiguous()  # (N, B, 3)
        trans = nom_perm[..., :2].unsqueeze(-1)  # (N, B, 2, 1)
        theta = nom_perm[..., 2]  # (N, B)

        c, s = torch.cos(theta), torch.sin(theta)  # (N, B)
        R_b = torch.stack(
            [torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2
        )  # (N, B, 2, 2)

        obs_points_b = obs_points.unsqueeze(0).expand(N, -1, -1, -1)  # (N, B, 2, P)
        point_flow_b = R_b.transpose(-1, -2) @ (obs_points_b - trans)  # (N, B, 2, P)

        return point_flow_b, R_b, obs_points_b

    def compute_R_b(self, nom_s: torch.Tensor):
        """
        Compute rotation matrices R_b from nom_s

        Args:
            nom_s: (3, N) or (B, 3, N)

        Returns:
            R_b: (N, 2, 2) or (N, B, 2, 2)
        """
        if nom_s.dim() == 2:
            nom_s_b = nom_s.unsqueeze(0)
        elif nom_s.dim() == 3:
            nom_s_b = nom_s
        else:
            raise ValueError("nom_s must have ndim 2 or 3")

        nom_perm = nom_s_b.permute(2, 0, 1)  # (N, B, 3)
        theta = nom_perm[..., 2]  # (N, B)

        c, s = torch.cos(theta), torch.sin(theta)
        R_b = torch.stack(
            [torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2
        )  # (N, B, 2, 2)

        if nom_s.dim() == 2:
            R_b = R_b.squeeze(1)  # (N, 2, 2)

        return R_b

    def compute_R_list(self, nom_s: torch.Tensor):
        if nom_s.dim() == 2:
            nom_s_b = nom_s.unsqueeze(0)
        elif nom_s.dim() == 3:
            nom_s_b = nom_s
        else:
            raise ValueError("nom_s must have ndim 2 or 3")

        nom_perm = nom_s_b.permute(2, 0, 1).contiguous()
        theta = nom_perm[:, :, 2]

        c, s = torch.cos(theta), torch.sin(theta)
        R_batched = torch.stack(
            [torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)],
            dim=-2)

        R_list = list(R_batched.unbind(0))
        if nom_s.dim() == 2:
            R_list = [R.squeeze(0) for R in R_list]
        return R_list

    def compute_mosaic_distance(self, nom_s: torch.Tensor, obs_points: torch.Tensor):
        """
        Compute DUNE distances for mosaic robot over arbitrary batch of states.
        nom_s: (3, N) or (3, T1) states
        obs_points: (2, P)
        Returns distance_b: (N, B, P)
        """
        if obs_points is None or obs_points.numel() == 0:
            return None
        # Flatten states to (N,3)
        if nom_s.dim() == 2:
            states_flat = nom_s.T  # (N,3)
        else:
            states_flat = nom_s.view(-1, nom_s.shape[-1])

        ratios = self.robot_params.mosaic_ratios.to(self.device)  # (B,1)
        translations = self.robot_params.mosaic_translations.to(self.device)  # (B,2)
        B = self.robot_params.num_of_polygons
        S = states_flat.shape[0]
        P = obs_points.shape[1]

        obs = obs_points.to(self.device)
        obs_scaled = obs.unsqueeze(0).expand(B, -1, -1).clone()  # (B,2,P)
        obs_scaled[:, :2, :] /= ratios.view(B, 1, 1)

        trans = states_flat[:, :2]  # (S,2)
        theta = states_flat[:, 2]
        c, s = torch.cos(theta), torch.sin(theta)
        R = torch.stack(
            (torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=1
        )  # (S,2,2)

        # Scale state positions: (x + t) / ratio
        trans_scaled = (trans.unsqueeze(1) + translations.view(1, B, 2)) / ratios.view(1, B, 1)  # (S,B,2)
        obs_scaled_sb = obs_scaled.unsqueeze(0).expand(S, -1, -1, -1)  # (S,B,2,P)
        trans_sb = trans_scaled.unsqueeze(-1)  # (S,B,2,1)
        R_sb = R.unsqueeze(1).expand(-1, B, -1, -1)  # (S,B,2,2)

        p0_sb = R_sb.transpose(-1, -2) @ (obs_scaled_sb - trans_sb)  # (S,B,2,P)

        point_flow_b = p0_sb.reshape(S * B, 2, P)
        R_b = R_sb.reshape(S * B, 2, 2)
        obs_points_b = obs_scaled_sb.reshape(S * B, 2, P)

        distance = self.pan.dune_layer.batch_forward_fast(point_flow_b, R_b, obs_points_b)  # (S*B, P)
        distance_b = distance.view(S, B, P) * ratios.view(1, B, 1)
        return distance_b

    def command(self, state: torch.Tensor, obs_points=None):
        """
        Compute control command and return info dict.
        
        Returns:
            tuple: (action, info) where
                - action: np.ndarray control command [v, delta]
                - info: dict with keys:
                    - 'stop': bool, True if minimum distance < collision_threshold
                    - 'arrive': bool, True if at goal within thresholds
                    - 'min_distance': float, minimum distance to obstacles
                    - 'goal_distance': float, distance to goal position
                    - 'goal_yaw_error': float, yaw error to goal
        """
        if obs_points is not None:
            if isinstance(obs_points, list):
                obs_points = torch.tensor(
                    obs_points, dtype=self.dtype, device=self.device
                )
            elif isinstance(obs_points, np.ndarray):
                obs_points = torch.tensor(obs_points, dtype=self.dtype, device=self.device)
            elif isinstance(obs_points, torch.Tensor):
                obs_points = obs_points.to(dtype=self.dtype, device=self.device)
            else:
                raise ValueError(f"obs_points must be list/np/tensor")
        
        self.obs_points = obs_points
        self.state = state.to(self.device)
        
        # Compute distances for info
        self.min_distance = None
        if obs_points is not None and obs_points.numel() > 0:
            # Get distance from DUNE for current state
            # state is (5, 1), extract pose (3, 1) for pan_forward
            current_pose = self.state[:3] if self.state.ndim == 2 else self.state[:3].view(3, 1)
            distance_b = self.pan_forward(current_pose, obs_points)
            if distance_b is not None:
                self.min_distance = float(distance_b.min().cpu())
        
        # Compute goal distance and yaw error (robust to different tensor shapes)
        def _extract_pose_from_state(s):
            """Return (3,) numpy array [x,y,yaw] from various torch tensor shapes."""
            if isinstance(s, torch.Tensor):
                if s.ndim == 2 and s.shape[1] == 1 and s.shape[0] >= 3:
                    return s[:3, 0].cpu().numpy()
                if s.ndim == 2 and s.shape[0] == 1 and s.shape[1] >= 3:
                    return s[0, :3].cpu().numpy()
                # fallback
                v = s.contiguous().view(-1)
                if v.numel() >= 3:
                    return v[:3].cpu().numpy()
                else:
                    # reshape to flat and pad if necessary
                    arr = v.cpu().numpy()
                    if arr.size == 1:
                        # try squeezing last dims
                        try:
                            return s.squeeze().cpu().numpy()[:3]
                        except Exception:
                            return np.pad(arr, (0, 3 - arr.size), mode='edge')[:3]
                    return np.pad(arr, (0, max(0, 3 - arr.size)), mode='edge')[:3]
            elif isinstance(s, np.ndarray):
                flat = s.flatten()
                if flat.size >= 3:
                    return flat[:3]
                return np.pad(flat, (0, 3 - flat.size), mode='edge')[:3]
            else:
                a = np.asarray(s).flatten()
                if a.size >= 3:
                    return a[:3]
                return np.pad(a, (0, 3 - a.size), mode='edge')[:3]

        state_pose = _extract_pose_from_state(self.state)
        # goal stored either as (1,3) or (3,) - extract robustly
        goal_pose = _extract_pose_from_state(self.goal if hasattr(self.goal, 'ndim') else self.goal)

        self.goal_distance = float(np.linalg.norm(state_pose[:2] - goal_pose[:2]))
        yaw_error = (state_pose[2] - goal_pose[2] + np.pi) % (2 * np.pi) - np.pi
        self.goal_yaw_error = float(abs(yaw_error))
        
        # MPPI controller expects state that can be flattened to 1D
        # Store original shape for use in get_trajectory
        state_for_mppi = self.state.view(-1)  # Flatten to 1D
        
        # Get acceleration command from MPPI
        with torch.no_grad():
            action = self.controller.command(state_for_mppi)
            
            # Compute next state to get velocity commands (like original neupan)
            # Use state.T if state is 2D (N, 1), otherwise unsqueeze to (1, N)
            if self.state.ndim == 2:
                next_state = self.dynamics(self.state.T, action)
            else:
                next_state = self.dynamics(self.state.unsqueeze(0), action)
            u_0 = next_state[0, 3:5].detach().cpu().numpy()  # v, delta (or w)
            
        # Build info dict
        info = {
            'stop': self.min_distance is not None and self.min_distance < self.collision_threshold,
            'arrive': (self.goal_distance < self.arrival_position_threshold and 
                      self.goal_yaw_error < self.arrival_yaw_threshold),
            'min_distance': self.min_distance,
            'goal_distance': self.goal_distance,
            'goal_yaw_error': self.goal_yaw_error,
        }
        
        return u_0, info

    def get_trajectory(self):
        if self.state is None:
            return None
        traj = []
        action_sequence = self.controller.get_action_sequence()
        # Use state.T to match original (if state is (5,1), state.T is (1,5))
        state = self.state.T
        for i in range(action_sequence.shape[0]):
            next_state = self.dynamics(state, action_sequence[i])
            state = next_state
            traj.append(state[:, :3])
        traj = torch.cat(traj, dim=0).detach().cpu().numpy()
        return traj

    def get_all_trajectory_rollouts(self):
        if self.controller.states is None:
            return None
        return self.controller.states[..., 0:3].mean(dim=0).detach().cpu().numpy()
