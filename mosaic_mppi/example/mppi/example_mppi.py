# Minimal example usage of mosaic_mppi package
import torch
from mosaic_mppi.robot.robot_config import RobotConfig
from mosaic_mppi.controller.mppi_controller import MPPIController


def main():
    robot = RobotConfig(name='simple_robot', state_dim=4, control_dim=2, dt=0.1)
    noise_sigma = 0.5 * torch.ones(robot.control_dim)
    controller = MPPIController(dynamics=robot.dynamics,
                                running_cost=robot.running_cost,
                                nx=robot.state_dim,
                                noise_sigma=noise_sigma,
                                num_samples=64,
                                horizon=10,
                                lambda_=1.0,
                                device='cpu')
    x = torch.tensor([0.5, -0.2, 0.1, 0.0])
    u = controller.command(x)
    print('Control:', u)

if __name__ == '__main__':
    main()
