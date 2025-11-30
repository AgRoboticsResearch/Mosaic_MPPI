"""IR-Sim based tractor example using standalone mosaic_mppi stack (no neupan deps)."""
import argparse
import sys
from pathlib import Path
import yaml
import numpy as np
import torch
import time

# Ensure repo root available
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import irsim
from mosaic_mppi.robot.robot_config import RobotConfig
from mosaic_mppi.mppi.mppi_handler import MPPIHandler
from mosaic_mppi.dune.dune import DUNE
from mosaic_mppi.pan.pan_lite import PanLite
from mosaic_mppi.utils import gen_inequal_from_vertex


def load_env_config(env_path):
    with open(env_path, "r") as f:
        return yaml.safe_load(f)


def load_planner_config():
    """Load planner.yaml to pick up mosaic_unit_vertices (matches original setup)."""
    planner_path = Path(__file__).parent / "planner.yaml"
    if planner_path.exists():
        with open(planner_path, "r") as f:
            return yaml.safe_load(f)
    return {}

def scan_to_points(robot_state, lidar_scan, sensor_offset=None, angle_range=None, down_sample=1, range_margin=0.02):
    """Convert lidar scan dict to global obstacle points (2, N)."""
    if lidar_scan is None or not isinstance(lidar_scan, dict):
        return None
    ranges = np.array(lidar_scan.get("ranges", []), dtype=np.float32)
    if ranges.size == 0:
        return None

    if angle_range is None:
        angle_range = (-np.pi, np.pi)
    
    angles = np.linspace(
        lidar_scan.get("angle_min", -np.pi),
        lidar_scan.get("angle_max", np.pi),
        len(ranges),
    )

    pts = []
    for r, ang in zip(ranges, angles):
        if r < (lidar_scan.get("range_max", 50.0) - range_margin) and r > lidar_scan.get("range_min", 0.0):
            if angle_range[0] < ang < angle_range[1]:
                pts.append(np.array([[r * np.cos(ang)], [r * np.sin(ang)]]))
    if not pts:
        return None

    point_array = np.hstack(pts)  # (2, N)
    point_array = point_array.reshape(2, -1)

    if sensor_offset is None:
        sensor_offset = [0, 0, 0]
    so = np.array(sensor_offset, dtype=np.float32).reshape(-1)
    if so.size == 2:
        so = np.concatenate([so, [0.0]])
    elif so.size == 0:
        so = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    c_off, s_off = np.cos(so[2]), np.sin(so[2])
    R_off = np.array([[c_off, -s_off], [s_off, c_off]], dtype=np.float32)
    t_off = so[:2].reshape(2, 1)
    temp_points = R_off @ point_array + t_off

    state = np.array(robot_state[:3], dtype=np.float32).reshape(-1)
    c, s = np.cos(state[2]), np.sin(state[2])
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    trans = state[:2].reshape(2, 1)
    points = (R @ temp_points + trans)[:, ::down_sample]
    return points


def build_stack(robot_cfg_yaml, goal_state, planner_cfg, device="auto"):
    # Auto-detect best device: MPS (Apple Silicon) > CUDA > CPU
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
            print("✓ Using MPS (Apple Silicon GPU) for acceleration")
        elif torch.cuda.is_available():
            device = "cuda"
            print("✓ Using CUDA GPU for acceleration")
        else:
            device = "cpu"
            print("✓ Using CPU (no GPU acceleration available)")
    else:
        print(f"✓ Using device: {device}")
    
    # Load planner parameters from YAML
    receding = planner_cfg.get("receding", 30)
    ref_speed = planner_cfg.get("ref_speed", 1.5)
    step_time = planner_cfg.get("step_time", 0.1)
    dune_max_num = planner_cfg.get("pan", {}).get("dune_max_num", 50)
    
    # Load threshold parameters
    collision_threshold = planner_cfg.get("collision_threshold", 0.1)
    arrival_position_threshold = planner_cfg.get("arrival_position_threshold", 0.2)
    arrival_yaw_threshold = planner_cfg.get("arrival_yaw_threshold", 0.1)
    
    # Load reference path parameters
    ref_path_cfg = planner_cfg.get("reference_path", {})
    ref_path_enabled = ref_path_cfg.get("enabled", False)
    ref_path_type = ref_path_cfg.get("path_type", "line")
    ref_path_weight = ref_path_cfg.get("weight", 0.5)
    
    # Load MPPI parameters from YAML
    mppi_cfg = planner_cfg.get("mppi", {})
    num_samples = mppi_cfg.get("num_samples", 400)
    noise_sigma = mppi_cfg.get("noise_sigma", [0.5, 0.5])
    lambda_val = mppi_cfg.get("lambda", 0.1)
    max_obs_num = mppi_cfg.get("max_obs_num", 10)

    wheelbase = robot_cfg_yaml.get("wheelbase", 1.6)
    vertices_list = robot_cfg_yaml.get("shape", {}).get("vertices_list", [])
    mosaic_unit_vertices = planner_cfg.get("robot", {}).get("mosaic_unit_vertices", [])
    max_speed = robot_cfg_yaml.get("vel_max", [2.0, 0.55])
    max_accel = robot_cfg_yaml.get("acce", [1.0, 1.0])

    robot = RobotConfig(
        name="tractor",
        state_dim=5,
        control_dim=2,
        dt=step_time,
        wheelbase=wheelbase,
        max_speed=max_speed,
        max_accel=max_accel,
        vertices_list=vertices_list,
        mosaic_unit_vertices=mosaic_unit_vertices,
    )

    # Load DUNE checkpoint from planner config or use default
    # Path is relative to mosaic_mppi/dune directory for portability
    dune_ckpt_rel = planner_cfg.get("pan", {}).get("dune_checkpoint", "checkpoints/acker_robot_square_scale/poly_0/model_5000.pth")
    
    # Resolve checkpoint path relative to mosaic_mppi/dune directory
    import mosaic_mppi.dune
    dune_module_dir = Path(mosaic_mppi.dune.__file__).parent
    dune_ckpt = dune_module_dir / dune_ckpt_rel
    
    if not dune_ckpt.exists():
        raise FileNotFoundError(f"DUNE checkpoint not found: {dune_ckpt}")
    
    robot_G = robot.G_unit
    robot_h = robot.h_unit
    if robot_G is None or robot_h is None:
        # Fallback: use first polygon vertices to build G/h
        verts = np.asarray(vertices_list[0]).T if vertices_list else np.array([[-1,1,1,-1],[1,1,-1,-1]],dtype=np.float32)
        from mosaic_mppi.utils import gen_inequal_from_vertex
        robot_G, robot_h = gen_inequal_from_vertex(verts)

    dune = DUNE(
        receding=receding,
        checkpoint=str(dune_ckpt),
        robot_G=robot_G,
        robot_h=robot_h,
        dune_max_num=dune_max_num,
        train_kwargs={"direct_train": True},
        robot_name="mppi_robot",
        part_name="poly_0",
    )
    dune.to(device)

    pan = PanLite(receding=receding, step_time=step_time, robot=robot, dune_layer=dune, dune_max_num=dune_max_num)
    mppi = MPPIHandler(
        robot=robot,
        receding=receding,
        step_time=step_time,
        ref_speed=ref_speed,
        num_samples=num_samples,
        noise_sigma=noise_sigma,
        lambda_=lambda_val,
        max_obs_num=max_obs_num,
        collision_threshold=collision_threshold,
        arrival_position_threshold=arrival_position_threshold,
        arrival_yaw_threshold=arrival_yaw_threshold,
        device=device,
    )
    mppi.set_pan(pan)
    mppi.update_goal(goal_state)
    
    # Set reference path weight
    mppi.hyperparameters["w_ref_traj"] = ref_path_weight
    
    return robot, mppi, ref_path_enabled, ref_path_type


def main(env_file="env.yaml", save_animation=False, ani_name="mppi_animation"):
    env_path = Path(__file__).parent / env_file
    cfg = load_env_config(env_path)
    env = irsim.make(str(env_path), save_ani=save_animation)
    env.step(np.array([0, 0]))

    robot_cfg = cfg["robot"][0]
    try:
        goal_state = np.array(env.robot.goal, dtype=np.float32)
    except Exception:
        goal_state = np.array(robot_cfg.get("goal", [40, 12, 0, 0]), dtype=np.float32)

    sensor_offset = [0, 0, 0]
    try:
        sensor_offset = robot_cfg.get("sensors", [{}])[0].get("offset", [0, 0, 0])
    except Exception:
        pass

    # Load planner configuration
    planner_cfg = load_planner_config()
    device = planner_cfg.get("device", "auto")
    
    # Load lidar parameters
    lidar_cfg = planner_cfg.get("lidar", {})
    angle_range = tuple(lidar_cfg.get("angle_range", [-np.pi, np.pi]))
    down_sample = lidar_cfg.get("down_sample", 1)
    range_margin = lidar_cfg.get("range_margin", 0.02)
    
    # Load simulation parameters
    sim_cfg = planner_cfg.get("simulation", {})
    max_iterations = sim_cfg.get("max_iterations", 2000)
    print_interval = sim_cfg.get("print_interval", 20)
    animation_end_delay = sim_cfg.get("animation_end_delay", 3)

    robot, mppi, ref_path_enabled, ref_path_type = build_stack(robot_cfg, goal_state, planner_cfg, device=device)

    # Set up reference path from initial position to goal
    if ref_path_enabled:
        # Get initial robot state
        initial_state = env.get_robot_state()
        start_pose = [initial_state[0], initial_state[1], initial_state[2]]
        goal_pose = [goal_state[0], goal_state[1], goal_state[2]]
        
        mppi.set_reference_path(start_pose, goal_pose, curve_style=ref_path_type)
        print(f"✓ Reference path enabled: {ref_path_type} path from {start_pose[:2]} to {goal_pose[:2]}")
        
        # Print reference path info
        if mppi.ref_path is not None and hasattr(mppi.ref_path, 'path') and mppi.ref_path.path is not None:
            print(f"  Reference path generated: {len(mppi.ref_path.path)} waypoints")
    else:
        print("ℹ Reference path tracking disabled")

    total_time = 0.0
    t_interval = 0.0
    for i in range(max_iterations):
        if env.status == "Arrived":
            print("Arrived at the goal")
            if total_time > 0:
                print(f"Average MPPI command time: {total_time / i * 1000:.2f} ms")
            break

        robot_state = env.get_robot_state()
        robot_vel = env.get_robot_velocity()
        lidar_scan = env.get_lidar_scan()

        points_np = scan_to_points(robot_state, lidar_scan, sensor_offset=sensor_offset, 
                                   angle_range=angle_range, down_sample=down_sample, 
                                   range_margin=range_margin)
        obs_points = torch.zeros(2, 0)
        if points_np is not None:
            obs_points = torch.from_numpy(points_np.copy()).float()

        rs = np.asarray(robot_state).reshape(-1)
        rv = np.asarray(robot_vel).reshape(-1)
        # Create (5, 1) state like original: [[x], [y], [yaw], [v], [delta]]
        base_state = np.concatenate([rs[:3], rv[:2]]).reshape(-1, 1)
        state = torch.from_numpy(base_state).float()

        # Time the MPPI command
        t_start = time.perf_counter()
        action, info = mppi.command(state, obs_points)
        t_elapsed = time.perf_counter() - t_start
        t_interval += t_elapsed
        total_time += t_elapsed

        # Check info conditions (like neupan)
        if info["stop"]:
            print(f"⚠️  MPPI stops at step {i}: minimum distance {info['min_distance']:.3f}m < {planner_cfg.get('collision_threshold', 0.1)}m")
            break
        
        if info["arrive"]:
            print(f"✓ MPPI arrived at step {i}: pos_dist={info['goal_distance']:.3f}m, yaw_err={info['goal_yaw_error']:.3f}rad")
            if total_time > 0:
                print(f"Average MPPI command time: {total_time / (i+1) * 1000:.2f} ms")
            break

        # Get trajectories for visualization
        opt_trajectory = mppi.get_trajectory()  # Optimal trajectory (best rollout)
        all_traj_rollouts = mppi.get_all_trajectory_rollouts()  # All sampled rollouts
        
        # Get reference trajectory if enabled
        ref_trajectory = None
        if mppi.use_ref_path and mppi.ref_path is not None:
            # Update reference path to track robot's progress
            # This is crucial - finds the closest point on the path and generates reference from there
            mppi.ref_path.closest_point(state[:3].cpu().numpy() if isinstance(state, torch.Tensor) else state[:3],
                                       threshold=mppi.ref_path.close_threshold,
                                       ind_range=mppi.ref_path.ind_range)
            
            # Generate reference trajectory for current state
            current_state_np = state.cpu().numpy() if isinstance(state, torch.Tensor) else state
            avg_vel = np.zeros((2, mppi.receding))
            nom_s, nom_u, ref_s, ref_us = mppi.ref_path.generate_nom_ref_state(
                current_state_np, avg_vel, float(mppi.ref_speed)
            )
            # ref_s is (3, T+1), convert to list of (4, 1) arrays for drawing
            # Format: [[x], [y], [yaw], [gear=1]] for each point
            ref_trajectory = []
            for t in range(ref_s.shape[1]):
                point = np.array([[ref_s[0, t]], [ref_s[1, t]], [ref_s[2, t]], [1.0]])
                ref_trajectory.append(point)
            
            # Check distance from rollout end poses to reference path
            if all_traj_rollouts is not None and i % 50 == 0:  # Check every 50 steps
                # Get end poses of all rollouts: all_traj_rollouts is (K, 3, T)
                end_poses = all_traj_rollouts[:, :, -1]  # (K, 3) - [x, y, yaw] for each rollout
                ref_end = ref_s[:, -1:].T  # (1, 3) - reference end pose
                
                # Calculate distances
                pos_errors = np.linalg.norm(end_poses[:, :2] - ref_end[:, :2], axis=1)
                mean_dist = np.mean(pos_errors)
                min_dist = np.min(pos_errors)
                max_dist = np.max(pos_errors)
                
                if i == 0 or i % 100 == 0:  # Print occasionally
                    print(f"  Rollout end distances to ref path: mean={mean_dist:.3f}m, min={min_dist:.3f}m, max={max_dist:.3f}m (path_idx={mppi.ref_path.point_index}/{len(mppi.ref_path.cur_curve)})")

        # Draw visualization (same style as neupan)
        if points_np is not None and points_np.shape[1] > 0:
            env.draw_points(points_np, s=20, c="r", refresh=True)
        
        # Draw all rollouts in light cyan (background)
        if all_traj_rollouts is not None:
            for j in range(all_traj_rollouts.shape[0]):
                env.draw_trajectory(all_traj_rollouts[j].T, "c", linewidth=0.5, alpha=0.15, refresh=True)
        
        # Draw optimal trajectory in red (like neupan)
        if opt_trajectory is not None:
            env.draw_trajectory(opt_trajectory.T, "r", linewidth=2, refresh=True)
        
        # Draw reference trajectory in blue (like neupan)
        # ref_trajectory is now a list of (4, 1) arrays, matching the format
        if ref_trajectory is not None:
            env.draw_trajectory(ref_trajectory, "b", linewidth=2, refresh=True)

        cmd = action.reshape(-1).astype(np.float32)
        env.step(cmd)
        
        # Draw initial reference path on first iteration (like neupan)
        if i == 0 and mppi.ref_path is not None and mppi.ref_path.path is not None:
            env.draw_trajectory(mppi.ref_path.path, traj_type="-k", show_direction=False)

        if (i % print_interval) == 0:
            dist = info['goal_distance']
            px = float(rs[0])
            py = float(rs[1])
            v0 = float(rv[0])
            n_obs = points_np.shape[1] if points_np is not None else 0
            min_d = info['min_distance'] if info['min_distance'] is not None else float('inf')
            print(f"Step {i}: pos=({px:.2f}, {py:.2f}) v={v0:.2f} action={action} "
                  f"dist={dist:.2f} min_d={min_d:.2f} | obs={n_obs} mppi_time={t_interval*1000/print_interval:.1f}ms")
            t_interval = 0.0

        env.render()

    env.end(animation_end_delay, ani_name=ani_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-a", "--save_animation", action="store_true", help="save animation")
    parser.add_argument("--env", type=str, default="env.yaml")
    args = parser.parse_args()
    main(env_file=args.env, save_animation=args.save_animation)
