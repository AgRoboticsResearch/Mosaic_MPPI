# Copy of InitialPath logic (simplified)
import torch

class InitialPath:
    def __init__(self, waypoints: torch.Tensor):
        self.waypoints = waypoints  # shape (N, dim)

    def sample(self, num_points: int) -> torch.Tensor:
        N = self.waypoints.shape[0]
        if num_points >= N:
            return self.waypoints
        idx = torch.linspace(0, N - 1, num_points).long()
        return self.waypoints[idx]
