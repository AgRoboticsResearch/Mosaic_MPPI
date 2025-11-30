import torch
from mosaic_mppi.utils import downsample_decimation


class PanLite:
    """Minimal PAN-like wrapper for mosaic robots using a single DUNE layer."""

    def __init__(self, receding: int, step_time: float, robot, dune_layer, dune_max_num: int = 100):
        self.T = receding
        self.dt = step_time
        self.dune_max_num = dune_max_num
        self.robot = robot
        self.is_mosaic = getattr(robot, "is_mosaic", False)
        self.num_of_polygons = getattr(robot, "num_of_polygons", 1)
        self.dune_layer = dune_layer

    def generate_point_flow(self, nom_s: torch.Tensor, obs_points: torch.Tensor):
        """Generate batched point flow and rotation matrices for collision checking."""
        if obs_points.shape[1] > self.dune_max_num:
            obs_points = torch.tensor(
                downsample_decimation(obs_points.cpu().numpy(), self.dune_max_num),
                dtype=obs_points.dtype,
                device=obs_points.device,
            )

        if self.is_mosaic:
            return self.generate_point_flow_mosaic(nom_s, obs_points)
        else:
            point_flow_b, R_b = self.batch_state_transform(nom_s, obs_points)
            obs_points_b = obs_points.unsqueeze(0).expand(nom_s.shape[1], -1, -1)
            return point_flow_b, R_b, obs_points_b

    def generate_point_flow_mosaic(self, nom_s: torch.Tensor, obs_points: torch.Tensor):
        """
        nom_s: (3, T1)
        obs_points: (2, P)
        Returns: point_flow_b, R_b, obs_points_b with batch size N*B.
        """
        ratios = self.robot.mosaic_ratios  # (B,1)
        translations = self.robot.mosaic_translations  # (B,2)
        B = self.num_of_polygons
        T1 = self.T + 1
        assert nom_s.shape[1] == T1

        nom_s_b = nom_s.unsqueeze(0).expand(B, -1, -1).clone()
        nom_s_b[:, :2, :] += translations.view(B, 2, 1)
        scaled_nom_s_b = nom_s_b.clone()
        scaled_nom_s_b[:, :2, :] /= ratios.view(B, 1, 1)

        scaled_obs_b = obs_points.unsqueeze(0).expand(B, -1, -1).clone()
        scaled_obs_b[:, :2, :] /= ratios.view(B, 1, 1)

        point_flow_list, R_list, obs_points_list = self.generate_point_flow_batched(
            scaled_nom_s_b, scaled_obs_b
        )

        pf_stack = torch.stack(point_flow_list, dim=0)  # (T1, B, 2, P)
        pf_flat = pf_stack.permute(1, 0, 2, 3).reshape(B * T1, 2, -1)
        point_flow_b = pf_flat

        obs_stack = torch.stack(obs_points_list, dim=0)  # (T1, B, 2, P)
        obs_flat = obs_stack.permute(1, 0, 2, 3).reshape(B * T1, 2, -1)
        obs_points_b = obs_flat

        R_base_list = self.compute_R_list(nom_s)
        R_list_full = R_base_list * B
        R_b = torch.stack(R_list_full, dim=0)  # (T1*B, 2, 2)

        return point_flow_b, R_b, obs_points_b

    def generate_point_flow_batched(self, nom_s: torch.Tensor, obs_points: torch.Tensor):
        """
        nom_s: (B, 3, T1)
        obs_points: (B, 2, P)
        """
        if nom_s.dim() != 3:
            raise ValueError("nom_s must have shape (B,3,T1)")
        if obs_points.dim() != 3:
            raise ValueError("obs_points must have shape (B,2,P)")

        B, _, T1 = nom_s.shape
        times = torch.arange(0, T1, device=nom_s.device, dtype=nom_s.dtype).view(T1, 1, 1, 1)
        receding_obs = obs_points.unsqueeze(0) + times * 0  # no velocities

        nom_perm = nom_s.permute(2, 0, 1)  # (T1, B, 3)
        trans = nom_perm[:, :, 0:2].unsqueeze(-1)  # (T1, B, 2, 1)
        theta = nom_perm[:, :, 2]
        c, s = torch.cos(theta), torch.sin(theta)
        R_batched = torch.stack(
            [torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2
        )  # (T1, B, 2, 2)

        p0_batched = R_batched.transpose(-1, -2) @ (receding_obs - trans)

        point_flow_list = list(p0_batched.unbind(0))
        R_list = list(R_batched.unbind(0))
        obs_points_list = list(receding_obs.unbind(0))
        return point_flow_list, R_list, obs_points_list

    def batch_state_transform(self, states: torch.Tensor, obs_points: torch.Tensor):
        """
        states: (3, N)
        obs_points: (2, P)
        """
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

    def dune_batch_forward(self, nom_s: torch.Tensor, obs_points: torch.Tensor):
        """Compute distances via DUNE for a trajectory nom_s (3,T1)."""
        if obs_points is None:
            return None
        point_flow_b, R_b, obs_points_b = self.generate_point_flow(nom_s, obs_points)
        distance_b = self.dune_layer.batch_forward_fast(point_flow_b, R_b, obs_points_b)
        return distance_b
