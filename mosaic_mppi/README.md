# Mosaic MPPI - Standalone MPPI Controller with DUNE Collision Checking

A standalone Model Predictive Path Integral (MPPI) controller with DUNE (Deep Unfolded Neural Encoder) for collision checking on mosaic-shaped robots. This package is fully self-contained and can be deployed independently without the original neupan framework.

## Key Features

- 🚀 **Standalone Package**: No dependency on neupan or external example directories
- 🎮 **GPU Acceleration**: Auto-detects MPS (Apple Silicon), CUDA, or falls back to CPU
- ⚙️ **YAML-Driven Configuration**: All parameters loaded from config files (zero magic numbers)
- 📊 **Rich Info Interface**: Returns collision warnings, arrival status, and diagnostic metrics
- 📦 **Portable Checkpoints**: Pre-trained DUNE models bundled within package
- 🔧 **Flexible Robot Shapes**: Supports single polygon or mosaic multi-polygon robots
- 🛣️ **Reference Path Tracking**: Optional trajectory tracking with line, Dubins, or Reeds-Shepp paths

## Package Structure

```
mosaic_mppi/
├── __init__.py              # Package exports
├── README.md                # This file
├── config/                  # Configuration utilities
├── controller/              # MPPI controller
├── dune/                    # DUNE neural distance predictor
│   ├── checkpoints/         # Pre-trained DUNE models
│   │   └── robot_square/
│   │       └── model_5000.pth
│   ├── dune.py             # DUNE network module
│   ├── dune_train.py       # Training utilities
│   └── obs_point_net.py    # PointNet encoder
├── mppi/                    # Core MPPI implementation
│   ├── mppi.py             # Base MPPI algorithm
│   └── mppi_handler.py     # High-level MPPI interface
├── pan/                     # PAN-lite planning module
│   └── pan_lite.py
├── path/                    # Path generation utilities
├── robot/                   # Robot configuration
│   └── robot_config.py
├── utils/                   # Geometry and utility functions
└── example/                 # Example scripts
    └── mppi/
        ├── env.yaml         # Environment configuration
        ├── planner.yaml     # Planner parameters
        └── mppi_tractor_irsim.py  # Standalone example
```

## Installation

### Dependencies

Install core dependencies via pip:

```bash
pip install numpy torch pyyaml cvxpy arm-pytorch-utilities
```

For running examples with IR-Sim:
```bash
pip install ir-sim>=2.4.0
```

### Package Installation

```bash
# Development mode (recommended for customization)
cd /path/to/Mosaic_MPPI
pip install -e .

# Or directly use as module
export PYTHONPATH=/path/to/Mosaic_MPPI:$PYTHONPATH
```

## Quick Start

### Minimal Example

```python
import torch
import numpy as np
from mosaic_mppi.robot.robot_config import RobotConfig
from mosaic_mppi.mppi.mppi_handler import MPPIHandler
from mosaic_mppi.dune.dune import DUNE
from mosaic_mppi.pan.pan_lite import PanLite

# 1. Configure robot (Ackermann kinematics with mosaic shape)
robot = RobotConfig(
    name="tractor",
    state_dim=5,           # [x, y, yaw, v, delta]
    control_dim=2,         # [a, d_delta]
    dt=0.1,
    wheelbase=1.6,
    max_speed=[2.0, 0.55],  # [v_max, delta_max]
    max_accel=[1.0, 1.0],   # [a_max, d_delta_max]
    vertices_list=[         # List of polygon vertices
        [[0.75, 1.75], [-0.25, 1.75], [-0.25, 0.75], [0.75, 0.75]],
        [[0.75, -0.25], [-0.25, -0.25], [-0.25, -1.25], [0.75, -1.25]],
        # ... more polygons
    ],
    mosaic_unit_vertices=[[-1., 1.], [1., 1.], [1., -1.], [-1., -1.]]
)

# 2. Load DUNE collision checker
dune = DUNE(
    receding=30,
    checkpoint="checkpoints/robot_square/model_5000.pth",  # Relative to mosaic_mppi/dune/
    robot_G=robot.G_unit,
    robot_h=robot.h_unit,
    dune_max_num=50,
)
dune.to("mps")  # or "cuda", "cpu"

# 3. Create PAN-lite planner
pan = PanLite(
    receding=30,
    step_time=0.1,
    robot=robot,
    dune_layer=dune,
    dune_max_num=50
)

# 4. Create MPPI handler
mppi = MPPIHandler(
    robot=robot,
    receding=30,
    step_time=0.1,
    ref_speed=1.5,
    num_samples=250,
    noise_sigma=[0.5, 0.5],
    lambda_=0.1,
    max_obs_num=10,
    collision_threshold=0.1,
    arrival_position_threshold=0.2,
    arrival_yaw_threshold=0.1,
    device="mps"  # or "auto" for auto-detection
)
mppi.set_pan(pan)
mppi.update_goal([40.0, 12.0, 0.0, 0.0])  # [x, y, yaw, v_goal]

# 5. (Optional) Enable reference path tracking
mppi.set_reference_path(
    start=[10.0, 42.0, -1.57],
    goal=[40.0, 12.0, 0.0],
    curve_style="line"  # or "dubins", "reeds_shepp"
)

# 6. Control loop
state = torch.tensor([[10.0], [42.0], [-1.57], [0.0], [0.0]])  # (5, 1)
obs_points = torch.randn(2, 100)  # (2, N) obstacle points in global frame

action, info = mppi.command(state, obs_points)

print(f"Action: {action}")  # [v, delta]
print(f"Stop: {info['stop']}, Arrive: {info['arrive']}")
print(f"Min distance: {info['min_distance']:.3f}m")
print(f"Goal distance: {info['goal_distance']:.3f}m")
```

## API Reference

### MPPIHandler

Main interface for MPPI control.

#### Constructor

```python
MPPIHandler(
    robot: RobotConfig,
    receding: int = 30,              # Planning horizon steps
    step_time: float = 0.1,          # Time step (seconds)
    ref_speed: float = 1.5,          # Reference speed (m/s)
    num_samples: int = 250,          # MPPI samples
    noise_sigma: list = [0.5, 0.5],  # Control noise [a, d_delta]
    lambda_: float = 0.1,            # MPPI temperature
    max_obs_num: int = 10,           # Max obstacles in cost
    collision_threshold: float = 0.1,      # Stop threshold (m)
    arrival_position_threshold: float = 0.2, # Arrival pos tolerance (m)
    arrival_yaw_threshold: float = 0.1,     # Arrival yaw tolerance (rad)
    device: str = "auto"             # "auto", "cpu", "cuda", "mps"
)
```

#### Methods

**`command(state, obs_points)`**
- **Args:**
  - `state`: torch.Tensor of shape `(5, 1)` or `(5,)` - robot state `[x, y, yaw, v, delta]`
  - `obs_points`: torch.Tensor of shape `(2, N)` - obstacle points in global frame
- **Returns:** `(action, info)` tuple
  - `action`: np.ndarray of shape `(2,)` - control `[v, delta]`
  - `info`: dict with keys:
    - `stop`: bool - True if `min_distance < collision_threshold`
    - `arrive`: bool - True if at goal within thresholds
    - `min_distance`: float - minimum distance to obstacles (from DUNE)
    - `goal_distance`: float - Euclidean distance to goal position
    - `goal_yaw_error`: float - absolute yaw error to goal (radians)

**`update_goal(goal)`**
- **Args:** `goal` - array-like `[x, y, yaw]` or `[x, y, yaw, v_goal]`
- Updates the goal state for trajectory optimization

**`set_reference_path(start, goal, curve_style="line")`**
- **Args:**
  - `start`: array-like `[x, y, yaw]` - starting pose
  - `goal`: array-like `[x, y, yaw]` - goal pose
  - `curve_style`: str - `"line"`, `"dubins"`, or `"reeds_shepp"`
- Enables reference path tracking cost (similar to NRMP's C0_cost)
- Automatically updates the MPPI goal to match the reference path endpoint
- The reference trajectory is visualized as a blue line in IR-Sim examples

**`disable_reference_path()`**
- Disables reference path tracking cost

**`get_trajectory()`**
- **Returns:** np.ndarray of shape `(receding, 3)` - optimized trajectory `[x, y, yaw]`

**`get_all_trajectory_rollouts()`**
- **Returns:** np.ndarray of shape `(num_samples, receding, 3)` - all sampled trajectories

### RobotConfig

Robot configuration dataclass.

```python
RobotConfig(
    name: str,
    state_dim: int = 5,           # State dimension
    control_dim: int = 2,         # Control dimension
    dt: float = 0.1,              # Time step
    wheelbase: float = 1.6,       # Ackermann wheelbase
    max_speed: list = [2.0, 0.55],    # [v_max, delta_max]
    max_accel: list = [1.0, 1.0],     # [a_max, d_delta_max]
    vertices_list: list = None,       # List of polygon vertices
    mosaic_unit_vertices: list = None # Unit square vertices for mosaic
)
```

**Properties:**
- `is_mosaic`: bool - True if multi-polygon robot
- `num_of_polygons`: int - Number of polygons
- `G_unit`, `h_unit`: np.ndarray - Half-space representation for mosaic
- `mosaic_ratios`, `mosaic_translations`: torch.Tensor - Scaling and translation

### DUNE

Deep Unfolded Neural Encoder for distance prediction.

```python
DUNE(
    receding: int,              # Planning horizon
    checkpoint: str,            # Path to .pth file (relative to mosaic_mppi/dune/)
    robot_G: np.ndarray,        # Half-space G matrix
    robot_h: np.ndarray,        # Half-space h vector
    dune_max_num: int = 50,     # Max obstacle points
    train_kwargs: dict = {}
)
```

## Configuration Files

### planner.yaml

Complete configuration example:

```yaml
# Planning parameters
receding: 30                    # Planning horizon steps
step_time: 0.1                  # Time step (seconds)
ref_speed: 1.5                  # Reference speed (m/s)
device: 'auto'                  # 'auto', 'cpu', 'cuda', 'mps'
time_print: True

# Info dict thresholds
collision_threshold: 0.1        # Min distance to stop (meters)
arrival_position_threshold: 0.2 # Position tolerance for arrival (meters)
arrival_yaw_threshold: 0.1      # Yaw tolerance for arrival (radians)

# Reference path tracking
reference_path:
  enabled: True                 # Enable reference path tracking cost
  path_type: 'line'             # 'line', 'dubins', or 'reeds_shepp'
  weight: 0.5                   # Weight for reference trajectory tracking

# MPPI controller parameters
mppi:
  num_samples: 250              # Number of trajectory samples
  noise_sigma: [0.5, 0.5]       # Control noise [a, d_delta]
  lambda: 0.1                   # Temperature parameter
  max_obs_num: 10               # Max obstacles in cost computation

# LiDAR processing
lidar:
  angle_range: [-3.14159, 3.14159]  # [-pi, pi]
  down_sample: 1                # Downsample factor
  range_margin: 0.02            # Range margin for filtering

# Simulation parameters
simulation:
  max_iterations: 2000          # Max control steps
  print_interval: 20            # Print every N steps
  animation_end_delay: 3        # Delay before closing (seconds)

# Robot configuration
robot:
  kinematics: 'acker'
  max_speed: [2.0, 0.55]
  max_acce: [1.0, 1.0]
  vertices: [...]               # Polygon vertices
  mosaic_unit_vertices: [[-1., 1.], [1., 1.], [1., -1.], [-1., -1.]]
  wheelbase: 1.6

# PAN-lite parameters
pan:
  iter_num: 3
  dune_max_num: 50
  dune_checkpoint: 'checkpoints/robot_square/model_5000.pth'
  iter_threshold: 0.1
```

### env.yaml

Environment configuration for IR-Sim examples (see `example/mppi/env.yaml`).

## Usage Patterns

### 1. Simple Point-to-Point Navigation

```python
# Initialize MPPI (see Quick Start)
mppi.update_goal([10.0, 5.0, 0.0])

for step in range(1000):
    # Get sensor data
    state = get_robot_state()       # (5, 1)
    obs_points = get_lidar_points()  # (2, N)
    
    # Compute control
    action, info = mppi.command(state, obs_points)
    
    # Check termination
    if info['arrive']:
        print("Goal reached!")
        break
    if info['stop']:
        print(f"Collision warning! Distance: {info['min_distance']:.2f}m")
        break
    
    # Apply control
    apply_control(action)
```

### 2. Waypoint Following

```python
waypoints = [[0, 0, 0], [10, 0, 0], [10, 10, np.pi/2], [0, 10, np.pi]]

for waypoint in waypoints:
    mppi.update_goal(waypoint)
    
    while True:
        action, info = mppi.command(state, obs_points)
        
        if info['arrive']:
            print(f"Reached waypoint {waypoint}")
            break
        
        apply_control(action)
        state = get_robot_state()
        obs_points = get_lidar_points()
```

### 3. Dynamic Obstacle Avoidance

```python
# Real-time obstacle updates
while not info['arrive']:
    # Update obstacles from sensors
    lidar_scan = get_lidar_scan()
    obs_points = scan_to_points(robot_state, lidar_scan)
    
    # MPPI automatically recomputes trajectory
    action, info = mppi.command(state, obs_points)
    
    if info['min_distance'] is not None:
        print(f"Closest obstacle: {info['min_distance']:.2f}m")
    
    apply_control(action)
```

### 4. Reference Path Tracking

```python
# Enable reference path from start to goal
mppi.set_reference_path(
    start=[0.0, 0.0, 0.0],
    goal=[10.0, 10.0, np.pi/2],
    curve_style="dubins"  # Smooth Dubins path
)

# The MPPI cost now includes trajectory tracking:
# - Position error: (x, y) deviation from reference
# - Heading error: yaw deviation from reference path
# - Adjustable weights via hyperparameters["q_s"]

while True:
    action, info = mppi.command(state, obs_points)
    
    # Reference path automatically updates as robot progresses
    # Visualized as blue line in IR-Sim
    
    if info['arrive']:
        break
    
    apply_control(action)
```

**Adjusting Reference Tracking Weights:**

```python
# Emphasize position tracking (x, y) over heading
mppi.hyperparameters["q_s"] = torch.tensor([2.0, 2.0, 0.5], device=device)

# Emphasize heading tracking
mppi.hyperparameters["q_s"] = torch.tensor([1.0, 1.0, 3.0], device=device)

# Balance all three (default)
mppi.hyperparameters["q_s"] = torch.tensor([1.0, 1.0, 1.0], device=device)
```

## Running Examples

### IR-Sim Example

```bash
cd mosaic_mppi/example/mppi
python mppi_tractor_irsim.py
```

**Expected output:**
```
✓ Using MPS (Apple Silicon GPU) for acceleration
✓ Reference path enabled: dubins path from [10.0, 42.0] to [40.0, 12.0]
  Reference path generated: 288 waypoints
  Updated MPPI goal to reference path end: (40.00, 12.00, 0.00)
Step 0: pos=(10.00, 42.00) v=0.00 action=[...] dist=32.14 min_d=3.45 | obs=85 mppi_time=45.2ms
  Rollout end distances to ref path: mean=1.234m, min=0.456m, max=2.567m (path_idx=15/288)
Step 20: pos=(10.15, 40.32) v=1.22 action=[...] dist=30.45 min_d=2.87 | obs=92 mppi_time=42.8ms
...
✓ MPPI arrived at step 180: pos_dist=0.18m, yaw_err=0.05rad
Average MPPI command time: 43.1 ms
```

**Visualization:**
- **Black dashed line**: Reference path (initial plan)
- **Blue line**: Reference trajectory (current horizon window)
- **Red line**: Optimal MPPI trajectory (best rollout)
- **Cyan lines**: All sampled trajectories (exploration)
- **Red points**: Obstacle points from LiDAR

**Command-line options:**
```bash
python mppi_tractor_irsim.py -a                    # Save animation
python mppi_tractor_irsim.py --env custom_env.yaml # Use custom environment
```

## Portability & Deployment

The package is **fully self-contained** and can be moved/deployed anywhere:

### ✅ What's Portable

1. **No hardcoded paths**: All checkpoint paths are relative to package root
2. **No external dependencies**: DUNE models bundled in `dune/checkpoints/`
3. **YAML configuration**: All parameters externalized to config files
4. **Module imports**: Uses package-relative imports only

### 📦 Moving the Package

```bash
# Copy anywhere
cp -r mosaic_mppi /path/to/deployment/

# Update PYTHONPATH
export PYTHONPATH=/path/to/deployment:$PYTHONPATH

# Or install as editable package
cd /path/to/deployment
pip install -e .
```

### 🔍 Verification

```bash
cd mosaic_mppi/example/mppi
python -c "from mosaic_mppi.mppi.mppi_handler import MPPIHandler; print('✓ Package OK')"
python mppi_tractor_irsim.py
```

## Performance

Typical performance on different devices:

| Device | MPPI Time (250 samples) | Notes |
|--------|------------------------|-------|
| Apple M1 Pro (MPS) | ~40-50 ms | GPU acceleration |
| Intel i7 (CPU) | ~120-150 ms | CPU fallback |
| NVIDIA RTX 3080 (CUDA) | ~25-35 ms | Best performance |

**Tips for optimization:**
- Reduce `num_samples` for faster planning (trade-off: solution quality)
- Adjust `receding` horizon based on environment complexity
- Use `max_obs_num` to limit obstacle points in cost computation

## Troubleshooting

### MPS Device Error
```
RuntimeError: Placeholder storage has not been allocated on MPS device!
```
**Solution:** Fixed in v1.1 - DUNE tensors now use `register_buffer()` for proper device movement.

### Import Error
```
ModuleNotFoundError: No module named 'mosaic_mppi'
```
**Solution:** Add to PYTHONPATH or install package:
```bash
export PYTHONPATH=/path/to/Mosaic_MPPI:$PYTHONPATH
# or
pip install -e /path/to/Mosaic_MPPI
```

### DUNE Checkpoint Not Found
```
FileNotFoundError: checkpoints/robot_square/model_5000.pth
```
**Solution:** Ensure checkpoint exists in `mosaic_mppi/dune/checkpoints/`. Path is relative to `mosaic_mppi/dune/` directory.

## License

This package is part of the Mosaic_MPPI project. See repository LICENSE for details.

## Citation

If you use this package in your research, please cite:

```bibtex
@software{mosaic_mppi,
  title={Mosaic MPPI: Standalone MPPI Controller with DUNE Collision Checking},
  author={Your Name},
  year={2024},
  url={https://github.com/AgRoboticsResearch/Mosaic_MPPI}
}
```

## Related Projects

- **neupan**: Original NeuPAN framework
- **IR-Sim**: Interactive robot simulator
- **MPPI**: Model Predictive Path Integral control
