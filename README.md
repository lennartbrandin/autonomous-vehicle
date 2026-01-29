# Gaze-Controlled Autonomous Vehicle

A ROS2-based autonomous driving system using **driver gaze tracking** for assisted driving. The vehicle stays on the road, interprets gaze direction for turn intentions, and stops when driver attention is insufficient.

> University project at UTC (Université de Technologie de Compiègne) - SY27 A25

[![Demo Video](images/smoother_trajectory.jpg)](https://cdn.lennartbrandin.com/SY27/smoother_trajectory.mp4)

*Click to watch the trajectory following demo*

## Features

- **Outer Perception**: LiDAR road detection with RANSAC plane fitting and adaptive intensity thresholding
- **Inner Perception**: Driver monitoring via Dlib — gaze tracking, head pose estimation, attention classification
- **Navigation**: Tentacle-based path planning with fork detection
- **Control**: PI speed control with gaze-influenced steering

## Architecture

![Architecture](images/UML.png)

## Quick Start

### Prerequisites

- [VS Code](https://code.visualstudio.com/) + [Dev Containers](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)
- [Docker](https://www.docker.com/)

### Setup

```bash
# Clone and open in VS Code, then "Reopen in Container"
git clone <repo-url>
cd sy27

# Install dependencies
uv sync

# Download sensor bags (optional)
uvx dvc[s3] pull bags/sy27_normal.dvc
```

## Running

**Quick start (replay mode):**
```bash
./launch.sh
```

**Or manually:**
```bash
# Terminal 1: Play bag
ros2 bag play bags/sy27_normal/ --loop

# Terminal 2: Preprocessing
python3 ws/src/preprocessing/preprocessing/truncate_zone.py

# Terminal 3: Navigation
python3 ws/src/navigation_p/navigation_p/tentacules.py

# Terminal 4: Visualization
ros2 launch foxglove_bridge foxglove_bridge_launch.xml
```

Open [Foxglove Studio](https://foxglove.dev/) and connect to `ws://localhost:8765`.

## Project Structure

```
ws/src/
├── preprocessing/    # LiDAR filtering (FilterPointCloud, GroundPlane)
├── InnerPercept/     # Driver monitoring (gaze, head pose)
├── navigation_p/     # Tentacle-based navigation
├── command/          # Vehicle control (PI controller)
└── vehicle_utils/    # Shared utilities
bags/                 # Recorded sensor data (DVC)
docs/                 # Tutorials
```

## Documentation

- [Architecture](docs/architecture.md)
- [ROS Tutorial](docs/ros_tutorial.md)
- [Git Workflow](docs/git_tutorial.md)
