import numpy as np
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA


class TentacleVisualizer:
    """Build and publish RViz markers for tentacles and metadata."""

    def __init__(self, node, corridor_half_width, speed, time_horizon):
        self.node = node
        self.pub = node.create_publisher(MarkerArray, '/tentacles_visualization', 10)
        self.corridor_half_width = corridor_half_width
        self.speed = speed
        self.time_horizon = time_horizon

    def publish(self, trajectories, best_idx, gaze_dir, smoothed_angle=None, is_fork=False, scores=None):
        marker_array = MarkerArray()
        marker_id = 0
        timestamp = self.node.get_clock().now().to_msg()

        markers, marker_id = self._create_tentacle_markers(trajectories, best_idx, timestamp, marker_id)
        marker_array.markers.extend(markers)
        
        # Add score labels for each tentacle
        if scores is not None:
            markers, marker_id = self._create_score_markers(trajectories, scores, best_idx, timestamp, marker_id)
            marker_array.markers.extend(markers)

        # Visualize smoothed angle trajectory
        if smoothed_angle is not None:
            markers, marker_id = self._create_smoothed_trajectory_marker(smoothed_angle, timestamp, marker_id)
            marker_array.markers.extend(markers)

        if best_idx >= 0 and best_idx < len(trajectories):
            markers, marker_id = self._create_corridor_markers(trajectories[best_idx], timestamp, marker_id)
            marker_array.markers.extend(markers)

        markers, marker_id = self._create_info_marker(best_idx, gaze_dir, smoothed_angle, is_fork, timestamp, marker_id)
        marker_array.markers.extend(markers)

        self.pub.publish(marker_array)
        self.node.get_logger().debug(f'Published {len(marker_array.markers)} visualization markers')

    def _create_marker_header(self, ns, marker_id, timestamp):
        m = Marker()
        m.header.frame_id = "pandora"
        m.header.stamp = timestamp
        m.ns = ns
        m.id = marker_id
        m.action = Marker.ADD
        return m

    def _create_tentacle_markers(self, trajectories, best_idx, timestamp, marker_id):
        markers = []
        for i, trajectory in enumerate(trajectories):
            marker = self._create_marker_header("tentacles", marker_id, timestamp)
            marker_id += 1
            marker.type = Marker.LINE_STRIP
            marker.scale.x = 0.15 if i == best_idx else 0.05
            marker.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0) if i == best_idx else ColorRGBA(r=0.5, g=0.5, b=0.5, a=0.5)
            marker.points = [Point(x=float(pt[0]), y=float(pt[1]), z=0.0) for pt in trajectory]
            markers.append(marker)
        return markers, marker_id

    def _create_smoothed_trajectory_marker(self, angle_deg, timestamp, marker_id):
        """Create a prominent marker showing the smoothed commanded trajectory."""
        markers = []
        
        # Generate trajectory for the smoothed angle
        num_steps = int(self.time_horizon * self.speed * 2)
        t_values = np.arange(num_steps) / 10.0
        
        if abs(angle_deg) <= 1e-6:
            x_vals = self.speed * t_values
            y_vals = np.zeros_like(t_values)
        else:
            radius = 1.0 / np.deg2rad(angle_deg)
            theta_values = (self.speed / radius) * t_values
            x_vals = radius * np.sin(theta_values)
            y_vals = radius * (1.0 - np.cos(theta_values))
        
        trajectory = np.column_stack((x_vals, y_vals))
        
        # Create thick, cyan-colored line for smoothed trajectory
        marker = self._create_marker_header("smoothed_trajectory", marker_id, timestamp)
        marker_id += 1
        marker.type = Marker.LINE_STRIP
        marker.scale.x = 0.25  # Thick line
        marker.color = ColorRGBA(r=0.0, g=1.0, b=1.0, a=0.9)  # Cyan, highly visible
        marker.points = [Point(x=float(pt[0]), y=float(pt[1]), z=0.1) for pt in trajectory]
        markers.append(marker)
        
        return markers, marker_id

    def _create_corridor_markers(self, trajectory, timestamp, marker_id):
        markers = []
        traj = np.asarray(trajectory, dtype=float)
        if traj.shape[0] < 2:
            return markers, marker_id

        segs = traj[1:] - traj[:-1]
        seg_lengths = np.hypot(segs[:, 0], segs[:, 1])
        cumlen = np.concatenate(([0.0], np.cumsum(seg_lengths)))
        traj_cut = traj if cumlen[-1] <= self.speed * self.time_horizon else traj[:np.searchsorted(cumlen, self.speed * self.time_horizon, side='right')+1]

        if traj_cut.shape[0] < 2:
            return markers, marker_id

        normals = self._compute_normals(traj_cut)
        left, right = traj_cut + normals * self.corridor_half_width, traj_cut - normals * self.corridor_half_width

        outline = self._create_marker_header("corridor", marker_id, timestamp)
        marker_id += 1
        outline.type = Marker.LINE_STRIP
        outline.scale.x = 0.08
        outline.color = ColorRGBA(r=0.0, g=0.0, b=1.0, a=1.0)
        outline.points = [Point(x=float(pt[0]), y=float(pt[1]), z=0.0) for pt in left]
        outline.points.extend([Point(x=float(pt[0]), y=float(pt[1]), z=0.0) for pt in reversed(right)])
        outline.points.append(Point(x=float(left[0][0]), y=float(left[0][1]), z=0.0))
        markers.append(outline)

        fill = self._create_marker_header("corridor_fill", marker_id, timestamp)
        marker_id += 1
        fill.type = Marker.TRIANGLE_LIST
        fill.color = ColorRGBA(r=0.0, g=0.0, b=1.0, a=0.2)
        for j in range(len(left) - 1):
            fill.points.extend([
                Point(x=float(left[j][0]), y=float(left[j][1]), z=0.0),
                Point(x=float(left[j+1][0]), y=float(left[j+1][1]), z=0.0),
                Point(x=float(right[j][0]), y=float(right[j][1]), z=0.0),
                Point(x=float(left[j+1][0]), y=float(left[j+1][1]), z=0.0),
                Point(x=float(right[j+1][0]), y=float(right[j+1][1]), z=0.0),
                Point(x=float(right[j][0]), y=float(right[j][1]), z=0.0),
            ])
        markers.append(fill)
        return markers, marker_id

    def _compute_normals(self, traj_cut):
        M = traj_cut.shape[0]
        if M < 2:
            return np.zeros((M, 2), dtype=float)

        tangents = np.zeros((M, 2), dtype=float)
        tangents[0] = traj_cut[1] - traj_cut[0]
        tangents[1:-1] = traj_cut[2:] - traj_cut[:-2]
        tangents[-1] = traj_cut[-1] - traj_cut[-2]

        norms = np.hypot(tangents[:, 0], tangents[:, 1])
        norms[norms == 0.0] = 1.0
        tangents_norm = tangents / norms[:, np.newaxis]

        normals = np.column_stack([-tangents_norm[:, 1], tangents_norm[:, 0]])
        return normals

    def _create_score_markers(self, trajectories, scores, best_idx, timestamp, marker_id):
        """Create text markers displaying scores above each tentacle."""
        markers = []
        for i, (trajectory, score) in enumerate(zip(trajectories, scores)):
            if len(trajectory) < 2:
                continue
            
            # Position the text at ~40% along the tentacle
            midpoint_idx = min(int(len(trajectory) * 0.4), len(trajectory) - 1)
            position = trajectory[midpoint_idx]
            
            marker = self._create_marker_header("score_labels", marker_id, timestamp)
            marker_id += 1
            marker.type = Marker.TEXT_VIEW_FACING
            marker.pose.position = Point(x=float(position[0]), y=float(position[1]), z=0.5)
            marker.scale.z = 0.4  # Text size
            
            # Highlight best tentacle with green, others in gray
            if i == best_idx:
                marker.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)  # Green
            else:
                marker.color = ColorRGBA(r=0.7, g=0.7, b=0.7, a=0.8)  # Gray
            
            marker.text = f"{score:.1f}"
            markers.append(marker)
        
        return markers, marker_id

    def _create_info_marker(self, best_idx, gaze_dir, smoothed_angle, is_fork, timestamp, marker_id):
        marker = self._create_marker_header("gaze_info", marker_id, timestamp)
        marker.type = Marker.TEXT_VIEW_FACING
        marker.pose.position = Point(x=5.0, y=5.0, z=2.0)
        marker.scale.z = 0.5
        # Color highlight when fork is detected
        marker.color = ColorRGBA(r=1.0, g=0.6 if is_fork else 1.0, b=0.6 if is_fork else 1.0, a=1.0)
        dir_str = {-1: 'Left', 0: 'Center', 1: 'Right', 2: 'Unknown'}.get(gaze_dir, 'Unknown')
        angle_str = f" | Smoothed: {smoothed_angle:.2f}°" if smoothed_angle is not None else ""
        fork_str = " | Fork: YES" if is_fork else " | Fork: no"
        marker.text = f"Gaze: {dir_str} | Best: {best_idx}{angle_str}{fork_str}"
        return [marker], marker_id + 1
