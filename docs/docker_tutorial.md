Enter the devcontainer shell (Or just do it in the vscode shell):
    - `docker exec -it <TAB,something-somewhat> fish` (Some random alliteration)

Foxglove bridge (inside the docker)
```bash
sudo apt install ros-$ROS_DISTRO-foxglove-bridge
ros2 launch foxglove_bridge foxglove_bridge_launch.xml
```