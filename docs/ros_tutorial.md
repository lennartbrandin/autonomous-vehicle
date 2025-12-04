# ROS 2 Cheat Sheet

## 🐢 Basic Commands

| Command | Description |
| :--- | :--- |
| `ros2 topic list` | Show all active topics. |
| `ros2 topic echo <topic>` | Print messages from a topic to the console. |
| `ros2 node list` | Show all active nodes. |
| `rqt_graph` | Visualize the node and topic graph. |

## 🛠️ Building & Sourcing

If you use the devcontainer, just enter `bs` this will do the following two:

1. **Build**:
   ```bash
   colcon build --symlink-install
   ```
2. **Source** (activate the workspace):
   - **Bash**: `source install/setup.bash`

## 🎒 Bag Files (Recordings)

Bag files are located in the `bags/` directory.

- **Structure**: `bags/<bag_name>/<file>.mcap`
- **Play a bag**:
  ```bash
  ros2 bag play bags/sy27_normal
  ```
  *(Replace `sy27_normal` with your specific bag folder name)*
