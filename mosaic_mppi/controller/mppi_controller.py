# MPPI Controller matching original MPPIHandler structure
import torch
from typing import Callable, Optional, List
import numpy as np

from mosaic_mppi.mppi.mppi import MPPI
from mosaic_mppi.dune.dune import DUNE

class MPPIController:
    def __init__(self,
                 dynamics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                 running_cost: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                 nx: int,
                 noise_sigma: torch.Tensor,
                 num_samples: int = 200,
                 horizon: int = 15,
                 lambda_: float = 1.0,
                 u_min: Optional[torch.Tensor] = None,
                 u_max: Optional[torch.Tensor] = None,
                 u_init: Optional[torch.Tensor] = None,
                 device: str = 'cpu'):
        self.device = device
        self.nx = nx
        self.dynamics_fn = dynamics
        
        # Convert 1D noise_sigma to diagonal covariance if needed
        if noise_sigma.ndim == 1:
            noise_sigma = torch.diag(noise_sigma)
        
        self.mppi = MPPI(dynamics=dynamics,
                         running_cost=running_cost,
                         nx=nx,
                         noise_sigma=noise_sigma,
                         num_samples=num_samples,
                         horizon=horizon,
                         lambda_=lambda_,
                         u_min=u_min,
                         u_max=u_max,
                         u_init=u_init,
                         device=device)
        self.dune: Optional[DUNE] = None
        self.state = None
        self.obs_points = None

    def attach_dune(self, dune: DUNE):
        self.dune = dune

    def command(self, x: torch.Tensor, obs_points: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute MPPI control command.
        Args:
            x: state tensor [x, y, yaw, v, delta]
            obs_points: optional obstacle points (2, P)
        Returns:
            action: [a, d_delta]
        """
        self.state = x
        if obs_points is not None:
            self.obs_points = obs_points
        return self.mppi.command(x)

    def update_running_cost(self, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]):
        self.mppi.running_cost = fn

    def get_trajectory(self):
        """Get nominal trajectory by rolling out action sequence from current state."""
        if self.state is None:
            return None
        
        trajectory = []
        action_sequence = self.mppi.get_action_sequence()
        state = self.state.unsqueeze(0)  # (1, nx)
        
        for i in range(action_sequence.shape[0]):
            next_state = self.dynamics_fn(state, action_sequence[i].unsqueeze(0))
            state = next_state
            trajectory.append(state[:, :3])  # [x, y, yaw]
        
        trajectory = torch.cat(trajectory, dim=0).detach().cpu().numpy()  # (T, 3)
        return trajectory
    
    def get_all_trajectory_rollouts(self):
        """Get all MPPI rollout trajectories (sampled)."""
        if self.mppi.states is None:
            return None
        # states shape: (M, K, T, nx) - we take mean over M rollouts
        return self.mppi.states[..., 0:3].mean(dim=0).detach().cpu().numpy()  # (K, T, 3)
    
    def rollout_costs(self, *args, **kwargs):
        return self.mppi._compute_rollout_costs(*args, **kwargs)
