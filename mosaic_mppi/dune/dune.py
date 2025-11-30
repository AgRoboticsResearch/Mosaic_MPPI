# Copy of original DUNE implementation with import path adapted to mosaic_mppi
"""DUNE (Deep Unfolded Neural Encoder)
Maps point flow to latent distance features (mu, lambda) and distances.
"""
import torch
from math import inf
from typing import Optional

from mosaic_mppi.dune.obs_point_net import ObsPointNet
from mosaic_mppi.dune.dune_train import DUNETrain
from mosaic_mppi.utils.conversions import np_to_tensor, to_device
from mosaic_mppi.utils.timing import time_it, file_check, repeat_mk_dirs

import sys

class DUNE(torch.nn.Module):
    def __init__(self, receding: int = 10, checkpoint=None, robot_G=None, robot_h=None,
                 dune_max_num: int = 100, train_kwargs: dict = dict(), robot_name=None, part_name=None) -> None:
        super(DUNE, self).__init__()
        self.T = receding
        self.max_num = dune_max_num
        self.robot_name = robot_name
        self.part_name = part_name

        # Register G and h as buffers so they move with .to(device)
        G_tensor = np_to_tensor(robot_G)
        h_tensor = np_to_tensor(robot_h)
        self.register_buffer('G', G_tensor)
        self.register_buffer('h', h_tensor)
        self.edge_dim = self.G.shape[0]
        self.state_dim = self.G.shape[1]

        self.model = to_device(ObsPointNet(2, self.edge_dim))
        self.load_model(checkpoint, train_kwargs)

        self.obstacle_points = None
        self.min_distance = inf

    def forward(self, point_flow, R_list, obs_points_list=None):
        if obs_points_list is None:
            obs_points_list = []
        mu_list, lam_list, sort_point_list, distance_list = [], [], [], []
        self.obstacle_points = obs_points_list[0] if obs_points_list else None
        total_points = torch.hstack(point_flow)
        with torch.no_grad():
            total_mu = self.model(total_points.T).T
        for index in range(self.T + 1):
            num_points = point_flow[index].shape[1]
            mu = total_mu[:, index * num_points : (index + 1) * num_points]
            R = R_list[index]
            p0 = point_flow[index]
            lam = (- R @ self.G.T @ mu)
            if mu.ndim == 1:
                mu = mu.unsqueeze(1)
                lam = lam.unsqueeze(1)
            distance = self.cal_objective_distance(mu, p0)
            if index == 0:
                self.min_distance = torch.min(distance)
            sort_indices = torch.argsort(distance)
            mu_list.append(mu[:, sort_indices])
            lam_list.append(lam[:, sort_indices])
            sort_point_list.append(obs_points_list[index][:, sort_indices])
            distance_list.append(distance[sort_indices])
        return mu_list, lam_list, sort_point_list, distance_list

    def batch_forward_fast(self, point_flow_b: torch.Tensor, R_b: torch.Tensor, obs_points_b: torch.Tensor):
        N = point_flow_b.shape[0]
        assert N == R_b.shape[0] == obs_points_b.shape[0]
        self.obstacle_points = obs_points_b[0, ...]
        with torch.inference_mode():
            total_points = point_flow_b.permute(0, 2, 1)
            total_mu = self.model(total_points)
        mu_b = total_mu.permute(2, 0, 1)
        distance_b = self.cal_objective_distance_batch(mu_b, point_flow_b)
        sorted_idx_b = torch.argsort(distance_b, dim=1)
        sorted_distance_b = torch.gather(distance_b, 1, sorted_idx_b)
        return sorted_distance_b

    def cal_objective_distance(self, mu: torch.Tensor, p0: torch.Tensor) -> torch.Tensor:
        temp = (self.G @ p0 - self.h).T.unsqueeze(2)
        muT = mu.T.unsqueeze(1)
        distance = torch.squeeze(torch.bmm(muT, temp))
        if distance.ndim == 0:
            distance = distance.unsqueeze(0)
        return distance

    def cal_objective_distance_batch(self, mu: torch.Tensor, p0: torch.Tensor) -> torch.Tensor:
        temp = torch.einsum('e i, t i p -> e t p', self.G, p0)
        temp = temp - self.h.view(-1, 1, 1)
        distance = (mu * temp).sum(dim=0)
        return distance

    def load_model(self, checkpoint: Optional[str] = None, train_kwargs: Optional[dict] = None):
        try:
            if checkpoint is None:
                raise FileNotFoundError
            self.abs_checkpoint_path = file_check(checkpoint)
            self.model.load_state_dict(torch.load(self.abs_checkpoint_path, map_location=torch.device('cpu')))
            to_device(self.model)
            self.model.eval()
        except FileNotFoundError:
            if train_kwargs is None or len(train_kwargs) == 0:
                print('No train kwargs provided. Default value will be used.')
                train_kwargs = dict()
            direct_train = train_kwargs.get('direct_train', False)
            if direct_train:
                print('train or test the model directly.')
                return
            if self.ask_to_train():
                self.train_dune(train_kwargs)
                if self.ask_to_continue():
                    self.model.load_state_dict(torch.load(self.full_model_name, map_location=torch.device('cpu')))
                    to_device(self.model)
                    self.model.eval()
                else:
                    print('You can set the new model path to the DUNE class to use the trained model.')
            else:
                print('Can not find checkpoint. Please check the path or train first.')
                raise FileNotFoundError

    def train_dune(self, train_kwargs):
        model_name = train_kwargs.get("model_name", self.robot_name)
        if self.part_name is not None:
            checkpoint_path = sys.path[0] + '/model' + '/' + model_name + '/' + self.part_name
        else:
            checkpoint_path = sys.path[0] + '/model' + '/' + model_name
        checkpoint_path = repeat_mk_dirs(checkpoint_path)
        self.train_model = DUNETrain(self.model, self.G, self.h, checkpoint_path)
        self.full_model_name = self.train_model.start(**train_kwargs)
        print('Complete Training. The model is saved in ' + self.full_model_name)

    def ask_to_train(self):
        while True:
            choice = input("Do not find the DUNE model; Do you want to train the model now, input Y or N:").upper()
            if choice == 'Y':
                return True
            elif choice == 'N':
                print('Please set the your model path for the DUNE layer.')
                sys.exit()
            else:
                print("Wrong input, Please input Y or N.")

    def ask_to_continue(self):
        while True:
            choice = input("Do you want to continue the case running, input Y or N:").upper()
            if choice == 'Y':
                return True
            elif choice == 'N':
                print('exit the case running.')
                sys.exit()
            else:
                print("Wrong input, Please input Y or N.")

    @property
    def points(self):
        return self.obstacle_points
