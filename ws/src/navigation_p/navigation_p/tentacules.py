import numpy as np
from scipy.spatial import cKDTree

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Int32
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rcl_interfaces.msg import SetParametersResult
from can_zoe_interfaces.msg import Kinematics
from geometry_msgs.msg import Point

from vehicle_utils.wrappers import time_func
from vehicle_utils.trajectory import compute_trajectory

from tentacle_visualizer import TentacleVisualizer


class TentaclesPublisherNode(Node):
    def __init__(self):
        super().__init__('tentacles_publisher')

        # --- Params ---
        self.speed = 3.5  # Default speed (m/s) - will be updated from kinematics
        self.min_speed = 3.5  # minimum speed to avoid blind/degenerate trajectories
        self.time_horizon = 4.0
        self.box_width = 3.0
        self.corridor_half_width = self.box_width / 2.0
        self.latest_gaze_direction = 0 # center by default
        # ROS2 parameters (defaults) and read their values directly
        self.wheelbase = float(self.declare_parameter('wheelbase', 2.588).value)
        self.min_speed = float(self.declare_parameter('min_speed', 3.5).value)
        self.time_horizon = float(self.declare_parameter('time_horizon', float(self.time_horizon)).value)
        self.angle_smoothing_factor = float(self.declare_parameter('angle_smoothing_factor', 0.8).value)
        # Gaze-related parameter: bonus applied to tentacle scores after fork detection
        self.gaze_gain = float(self.declare_parameter('gaze_gain', 25.0).value)

        # enforce min speed
        self.speed = max(self.speed, self.min_speed)
        # Fork detection with temporal window
        self.fork_detected_time = None  # Timestamp when fork was last detected
        self.fork_duration = 2.0  # Duration to apply gaze bonus after fork detection (seconds)

        # Track last speed used for trajectory computation
        self.last_trajectory_speed = None

        # Temporal smoothing
        self.previous_tentacle_idx = None
        self.previous_angle = 0.0
        self.hysteresis_bonus = 0.5

        # Truncation bounds
        self.truncate_bounds = ((1.0, 25.0), (-15.0, 15.0))

        # Precompute
        self.tentacles_angles = self._create_tentacle_angles()
        self.trajectories = None  # Will be computed when speed is known

        # Visualization
        self.visualizer = TentacleVisualizer(self, self.corridor_half_width, self.speed, self.time_horizon, self.wheelbase)

        # Parameter update callback to react to wheelbase changes
        self.add_on_set_parameters_callback(self._on_parameter_update)

        # QoS
        qos_policy = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # --- Topics: publishers ---
        self.angle_pub = self.create_publisher(Float32, '/angle', 10) #Smoothed best angle (rad)
        self.stop_pub = self.create_publisher(Int32, '/stop_nav', 10) #If 1, the car should stop

        # --- Topics: subscribers ---
        self.truncate_sub = self.create_subscription(
            PointCloud2,
            "/truncate_zone/LiDAR/ground_plane",
            self.truncate_zone_callback,
            qos_policy,
        )
        self.gaze_sub = self.create_subscription(
            Point,
            "/gaze/point",
            self.gaze_direction_callback,
            10,
        )
        self.kinematics_sub = self.create_subscription(
            Kinematics,
            "/vehicle/kinematics",
            self.kinematics_callback,
            qos_policy,
        )

    # --- Subscriber callbacks ---

    def gaze_direction_callback(self, msg):
        """Store the latest gaze direction from /fake_gaze."""
        self.latest_gaze_direction = msg.y
        self.get_logger().debug(f'Received gaze direction: {msg.y}')
        
    def kinematics_callback(self, msg):
        """Update vehicle speed from kinematics and recompute trajectories."""
        new_speed = max(self.min_speed, msg.longitudinal_speed + 0.01)  # enforce min speed to avoid blind trajectories
        
        # Recompute trajectories if speed changed significantly OR if trajectories don't exist
        if self.trajectories is None or abs(new_speed - self.speed) > 0.1:
            self.speed = new_speed
            self.trajectories = self._compute_tentacle_trajectories()
            self.last_trajectory_speed = self.speed
            self.visualizer.speed = self.speed
            self.visualizer.time_horizon = self.time_horizon
            self.get_logger().debug(f'Speed updated to {self.speed:.2f} m/s, trajectories recomputed')
        
    @time_func
    def truncate_zone_callback(self, msg):
        """Handle LiDAR callback: ingest points, compute scores, publish outputs."""
        # Ensure trajectories are initialized
        if self.trajectories is None:
            self.trajectories = self._compute_tentacle_trajectories()
        
        points = self._read_truncate_points(msg)
        self.get_logger().debug(f'Received {points.shape[0]} points')

        scores, best_idx, is_fork = self._compute_tentacle_scores(points)
        angle = self._publish_angle(best_idx)

        self.visualizer.publish(self.trajectories, best_idx, self.latest_gaze_direction, angle, is_fork=is_fork, scores=scores)
        self.get_logger().info(f'scores: {[f"{c:.2f}" for c in scores]} | Best: {best_idx} | Angle: {angle:.2f}°')

    # --- Publisher helper ---

    def _publish_angle(self, best_idx):
        """Publish the chosen tentacle angle with exponential smoothing."""
        target_angle = float(self.tentacles_angles[best_idx])
        smoothed_angle = (
            self.angle_smoothing_factor * target_angle
            + (1 - self.angle_smoothing_factor) * self.previous_angle
        )
        self.previous_angle = smoothed_angle
        rad_smoothed_angle = np.deg2rad(smoothed_angle)
        self.angle_pub.publish(Float32(data=rad_smoothed_angle))
        self.get_logger().debug(f'Target: {target_angle:.2f}° | Smoothed: {smoothed_angle:.2f}°')
        return smoothed_angle

    def publish_stop(self, scores, best_tentacle_index):
        """Publish stop signal if no good enough tentacle is found."""
        # scores are normalized by denom in _compute_tentacle_scores; convert back to raw count
        score_best = scores[best_tentacle_index]
        denom = max(1, self.speed * self.time_horizon)
        raw_best = score_best * denom
        stop_msg = Int32()
        if raw_best <= 10.0:
            stop_msg.data = 1
            self.get_logger().warn('No valid tentacle found, publishing stop signal.')
        else:
            stop_msg.data = 0
        self.stop_pub.publish(stop_msg)
    # --- Processing helpers ---

    def _read_truncate_points(self, msg):
        """Convert PointCloud2 to NumPy array and apply front-box truncation."""
        pts = pc2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        (x1, x2), (y1, y2) = self.truncate_bounds
        mask = (
            (pts[:, 0] >= x1) & (pts[:, 0] <= x2)
            & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
        )
        return pts[mask]

    def _create_tentacle_angles(self):
        return np.linspace(-25.0, 25.0, num=25)

    def _compute_tentacle_trajectories(self):
        trajectories = []
        # num_steps and internal time sampling handled inside compute_trajectory

        for angle in self.tentacles_angles:
            trajectory = compute_trajectory(angle, self.speed, self.time_horizon, self.wheelbase)
            trajectories.append(trajectory)

        return trajectories

    def _count_points_in_corridor(self, trajectory, point_cloud, kdtree):
        pts = point_cloud[:, :2]
        trajectory_center = np.mean(trajectory, axis=0)
        trajectory_spread = np.hypot(
            trajectory[:, 0] - trajectory_center[0],
            trajectory[:, 1] - trajectory_center[1],
        )
        search_radius = float(np.max(trajectory_spread)) + self.corridor_half_width
        nearby_indices = kdtree.query_ball_point(trajectory_center.tolist(), search_radius)
        nearby_points = pts[nearby_indices]

        segment_starts = trajectory[:-1]
        segment_ends = trajectory[1:]
        segment_vectors = segment_ends - segment_starts
        segment_lengths_squared = segment_vectors[:, 0] ** 2 + segment_vectors[:, 1] ** 2

        min_distance_squared = np.full(nearby_points.shape[0], np.inf)
        for seg_idx in range(len(segment_vectors)):
            seg_start = segment_starts[seg_idx]
            seg_vector = segment_vectors[seg_idx]
            seg_len_sq = segment_lengths_squared[seg_idx]
            point_to_start = nearby_points - seg_start
            projection_param = np.dot(point_to_start, seg_vector) / max(seg_len_sq, 1e-12)
            projection_param = np.clip(projection_param, 0.0, 1.0)
            closest_on_segment = seg_start + projection_param[:, np.newaxis] * seg_vector
            distance_squared = np.sum((nearby_points - closest_on_segment) ** 2, axis=1)
            min_distance_squared = np.minimum(min_distance_squared, distance_squared)

        points_in_corridor = min_distance_squared <= (self.corridor_half_width ** 2)
        return int(np.count_nonzero(points_in_corridor))

    @time_func
    def _compute_tentacle_scores(self, point_cloud):
        kdtree = cKDTree(point_cloud[:, :2])
        denom = max(1, self.speed * self.time_horizon)
       
        # Compute raw scores
        scores = np.empty(len(self.trajectories), dtype=float)
        for i, trajectory in enumerate(self.trajectories):
            raw_score = self._count_points_in_corridor(trajectory, point_cloud, kdtree=kdtree)
            scores[i] = raw_score / denom

        # Detect forks on raw scores (before bonuses interfere)
        top_two_indices = np.argsort(scores)[-2:]
        score_difference = abs(scores[top_two_indices[1]] - scores[top_two_indices[0]])
        angle_difference = abs(self.tentacles_angles[top_two_indices[1]] - self.tentacles_angles[top_two_indices[0]])
        is_fork = (score_difference < 5.0 and angle_difference >= 3.0)

        # Update fork detection timestamp
        current_time = self.get_clock().now().nanoseconds / 1e9
        if is_fork:
            self.fork_detected_time = current_time
            self.get_logger().debug(f'Fork detected (score_diff={score_difference:.2f}, angle_diff={angle_difference:.1f}°).')
        
        # Apply gaze bonus if within temporal window after fork detection
        if self.fork_detected_time is not None:
            time_since_fork = current_time - self.fork_detected_time
            if time_since_fork <= self.fork_duration:
                gaze_bonus = float(self.gaze_gain)  # Moderate bonus to nudge decision without dominating
                
                # Create mask based on gaze direction
                if self.latest_gaze_direction == -1:
                    mask = self.tentacles_angles > 1  # Left (positive angles)
                elif self.latest_gaze_direction == 1:
                    mask = self.tentacles_angles < -1  # Right (negative angles)
                else:
                    # Center: middle 3 tentacles
                    mask = np.abs(self.tentacles_angles) <= 1
                
                scores[mask] += gaze_bonus
                self.get_logger().debug(f'Gaze bonus {gaze_bonus} applied to {np.sum(mask)} tentacles ({time_since_fork:.1f}s since fork).')
            else:
                self.fork_detected_time = None

        # Apply hysteresis bonus: favor tentacles close to previous choice
        if self.previous_tentacle_idx is not None:
            n = len(scores)
            index_distances = np.abs(np.arange(n) - self.previous_tentacle_idx)
            if n > 1:
                proximity_factor = 1.0 - (index_distances / (n - 1))
            else:
                proximity_factor = np.ones_like(index_distances)
            proximity_bonuses = self.hysteresis_bonus * proximity_factor
            scores += proximity_bonuses

        # Final selection
        best_tentacle_index = int(np.argmax(scores))
        self.previous_tentacle_idx = best_tentacle_index
        
        return scores, best_tentacle_index, is_fork

    def _on_parameter_update(self, params):
        for p in params:
            try:
                if p.name == 'wheelbase':
                    self.wheelbase = float(p.value)
                    if self.visualizer is not None:
                        self.visualizer.wheelbase = self.wheelbase
                    self.trajectories = self._compute_tentacle_trajectories()
                    self.get_logger().info(f'wheelbase parameter updated to {self.wheelbase:.3f} m')

                elif p.name == 'min_speed':
                    self.min_speed = float(p.value)
                    # ensure current speed respects min_speed
                    if self.speed < self.min_speed:
                        self.speed = float(self.min_speed)
                        self.trajectories = self._compute_tentacle_trajectories()
                    self.get_logger().info(f'min_speed parameter updated to {self.min_speed:.3f} m/s')

                elif p.name == 'time_horizon':
                    self.time_horizon = float(p.value)
                    if self.visualizer is not None:
                        self.visualizer.time_horizon = self.time_horizon
                    self.trajectories = self._compute_tentacle_trajectories()
                    self.get_logger().info(f'time_horizon updated to {self.time_horizon:.3f} s')

                elif p.name == 'angle_smoothing_factor':
                    self.angle_smoothing_factor = float(p.value)
                    self.get_logger().info(f'angle_smoothing_factor updated to {self.angle_smoothing_factor:.3f}')
                elif p.name == 'gaze_gain':
                    try:
                        self.gaze_gain = float(p.value)
                        self.get_logger().info(f'gaze_gain parameter updated to {self.gaze_gain:.3f}')
                    except Exception:
                        pass
            except Exception:
                pass
        return SetParametersResult(successful=True)


def main():
    rclpy.init()
    tentacles_node = TentaclesPublisherNode()
    rclpy.spin(tentacles_node)
    tentacles_node.destroy_node()
    rclpy.shutdown()
    
if __name__ == '__main__':
    main()
