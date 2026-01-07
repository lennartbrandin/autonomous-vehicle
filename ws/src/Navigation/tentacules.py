import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Int32
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from vehicle_utils.wrappers import time_func
import numpy as np
from scipy.spatial import cKDTree
from tentacle_visualizer import TentacleVisualizer


class TentaclesPublisherNode(Node):
    """Publish tentacle costs, chosen angle, and angle topic."""

    def __init__(self):
        super().__init__('tentacles_publisher')
        self.speed = 3.0  # m/s
        self.time_horizon = 5.0  # seconds
        self.box_width = 3.0  # meters (corridor total width)
        self.corridor_half_width = self.box_width / 2.0
        self.latest_gaze_direction = -1
        self.gaze_gain = 0.05 # Cost influence per degree of tentacle angle
        
        # Temporal smoothing parameters
        self.previous_tentacle_idx = None
        self.previous_angle = 0.0
        self.hysteresis_bonus = 0.2  # Bonus for sticking with previous tentacle
        self.angle_smoothing_factor = 0.7  # 0=retain old angle, 1=instant change
        # Only keep points in a forward-facing box to save work downstream
        self.truncate_bounds = (
            (1.0, 25.0),   # x: forward distance
            (-15.0, 15.0), # y: lateral span
        )

        # Pre-compute tentacles angles and trajectories once
        self.tentacles_angles = self._create_tentacle_angles()
        self.trajectories = self._compute_tentacle_trajectories()

        self.visualizer = TentacleVisualizer(self, self.corridor_half_width, self.speed, self.time_horizon)

        self.angle_pub = self.create_publisher(Float32, '/angle', 10)
        
        # QoS profile to prevent message queuing/lag
        qos_policy = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,  # Keep only most recent to avoid lag
        )

        # Subscribe to the truncate zone low-intensity LiDAR topic
        self.truncate_sub = self.create_subscription(
            PointCloud2,
            "/truncate_zone/LiDAR/ground_plane",
            self.truncate_zone_callback,
            qos_policy
        )

        # Subscribe to the fake_gaze topic
        self.gaze_sub = self.create_subscription(
            Int32,
            "/fake_gaze",
            self.gaze_direction_callback,
            10
        )

    def _publish_angle(self, best_idx):
        """Publish the chosen tentacle angle with exponential smoothing."""
        target_angle = float(self.tentacles_angles[best_idx])
        
        # Apply exponential smoothing to reduce jitter
        smoothed_angle = (self.angle_smoothing_factor * target_angle + 
                         (1 - self.angle_smoothing_factor) * self.previous_angle)
        
        self.previous_angle = smoothed_angle
        
        self.angle_pub.publish(Float32(data=smoothed_angle))
        self.get_logger().debug(f'Target: {target_angle:.2f}° | Smoothed: {smoothed_angle:.2f}°')
        return smoothed_angle

    def gaze_direction_callback(self, msg):
        """Store the latest gaze direction from /fake_gaze."""
        self.latest_gaze_direction = msg.data
        self.get_logger().debug(f'Received gaze direction: {msg.data}')

    @time_func
    def truncate_zone_callback(self, msg):
        """Handle LiDAR callback: ingest points, compute costs, publish outputs."""
        points = self._read_truncate_points(msg)
        self.get_logger().debug(f'Received {points.shape[0]} points')

        costs, best_idx = self._compute_tentacle_costs(points)
        angle = self._publish_angle(best_idx)

        self.visualizer.publish(self.trajectories, best_idx, self.latest_gaze_direction, angle)
        self.get_logger().info(f'Costs: {[f"{c:.2f}" for c in costs]} | Best: {best_idx} | Angle: {angle:.2f}°')

    def _read_truncate_points(self, msg):
        """Convert PointCloud2 to a NumPy array of shape (N, 3) and apply front-box truncation."""
        pts = pc2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)

        (x1, x2), (y1, y2) = self.truncate_bounds # for Legibility
        mask = (
            (pts[:, 0] >= x1) & (pts[:, 0] <= x2)
            & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
        ) # Create filter on combined criteria
        
        return pts[mask]

    def _create_tentacle_angles(self):
        """Return the set of tentacle angles (degrees)."""
        return [-10, -5, -3, -2, -1, 0.01, 1, 2, 3, 5, 10]

    def _compute_tentacle_trajectories(self):
        """Generate circular arc trajectories for each tentacle angle as NumPy arrays."""
        trajectories = []
        num_steps = int(self.time_horizon * self.speed * 2)  # finer resolution
        t_values = np.arange(num_steps) / 10.0

        for angle in self.tentacles_angles:
            if abs(angle) <= 1e-6:
                x_vals = self.speed * t_values
                y_vals = np.zeros_like(t_values)
            else:
                radius = 1.0 / np.deg2rad(angle)
                theta_values = (self.speed / radius) * t_values
                x_vals = radius * np.sin(theta_values)
                y_vals = radius * (1.0 - np.cos(theta_values))
            trajectory = np.column_stack((x_vals, y_vals))
            trajectories.append(trajectory)

        return trajectories

    def _count_points_in_corridor(self, trajectory, point_cloud, kdtree):
        """
        Count LiDAR points inside a corridor tube following the tentacle trajectory.
        
        The corridor is defined as all points within corridor_half_width distance
        from the trajectory path.
        """
        pts = point_cloud[:, :2]
        
        # Step 1: Spatially filter points using KDTree (optimization)
        # Only consider points within a bounding circle around the trajectory
        trajectory_center = np.mean(trajectory, axis=0)
        trajectory_spread = np.hypot(
            trajectory[:, 0] - trajectory_center[0],
            trajectory[:, 1] - trajectory_center[1]
        )
        search_radius = float(np.max(trajectory_spread)) + self.corridor_half_width
        nearby_indices = kdtree.query_ball_point(trajectory_center.tolist(), search_radius)
        nearby_points = pts[nearby_indices]

        # Step 2: Break trajectory into line segments
        segment_starts = trajectory[:-1]  # First point of each segment
        segment_ends = trajectory[1:]     # Last point of each segment
        segment_vectors = segment_ends - segment_starts
        segment_lengths_squared = segment_vectors[:, 0]**2 + segment_vectors[:, 1]**2

        # Step 3: For each point, find minimum distance to ANY trajectory segment
        min_distance_squared = np.full(nearby_points.shape[0], np.inf) # Default Inf
        
        for seg_idx in range(len(segment_vectors)):
            # Get this segment's geometry
            seg_start = segment_starts[seg_idx]
            seg_vector = segment_vectors[seg_idx]
            seg_len_sq = segment_lengths_squared[seg_idx]
            
            # Compute projection_parameter a ∈ [0,1] for each point onto this segment
            # a=0 means point projects to segment start, a=1 means segment end
            point_to_start = nearby_points - seg_start
            projection_param = np.dot(point_to_start, seg_vector) / max(seg_len_sq, 1e-12)
            projection_param = np.clip(projection_param, 0.0, 1.0) # a
            
            # Find closest point on segment for each LiDAR point
            closest_on_segment = seg_start + projection_param[:, np.newaxis] * seg_vector
            
            # Compute squared distance from each point to its closest point on this segment
            distance_squared = np.sum((nearby_points - closest_on_segment)**2, axis=1)
            
            # Track minimum distance across all segments
            min_distance_squared = np.minimum(min_distance_squared, distance_squared)

        # Step 4: Count (road) points within corridor width
        points_in_corridor = min_distance_squared <= (self.corridor_half_width ** 2)
        return int(np.count_nonzero(points_in_corridor))

    @time_func
    def _compute_tentacle_costs(self, point_cloud):
        """Calculate cost for each tentacle and select the best one with temporal smoothing."""
        kdtree = cKDTree(point_cloud[:, :2])

        # Scaling factor to normalize counts (High speed/high time/dense cloud => more points)
        denom = max(1, self.speed * self.time_horizon * point_cloud.shape[0])

        gaze_bonus_map = {
            -1: -1,  # Left
            0: 0.0,  # Center / Unknown
            1: 1     # Right
        }
        gaze_bonus_mult = gaze_bonus_map[self.latest_gaze_direction]

        costs = []
        for i, trajectory in enumerate(self.trajectories):
            raw_cost = self._count_points_in_corridor(trajectory, point_cloud, kdtree=kdtree)
            cost = (raw_cost / denom) * 100.0
            costs.append(cost)

        # Find best and second-best to detect fork in road
        best_tentacle_index = int(np.argmax(costs))
        costs_array = np.array(costs)
        second_best_index = int(np.argsort(costs_array)[-2])  # Second highest cost
        
        cost_difference = abs(costs[best_tentacle_index] - costs[second_best_index])
        is_fork = cost_difference < 10.0  # Fork detected if costs are similar (threshold: 10.0)
        
        # Only apply gaze bonus when there's a fork/decision point
        if is_fork and self.latest_gaze_direction != 0:
            for i in range(len(costs)):
                gaze_bonus = self.tentacles_angles[i] * gaze_bonus_mult
                costs[i] -= self.gaze_gain * gaze_bonus
            
            # Recompute best tentacle after applying gaze bonus
            best_tentacle_index = int(np.argmax(costs))
            self.get_logger().debug(f'Fork detected (diff={cost_difference:.2f}). Gaze bonus applied.')
        
        # Update previous tentacle tracking
        self.previous_tentacle_idx = best_tentacle_index
        
        return costs, best_tentacle_index

if __name__ == '__main__':
    # Publish tentacle angles and visualization topics
    rclpy.init()
    tentacles_node = TentaclesPublisherNode()
    rclpy.spin(tentacles_node)
    tentacles_node.destroy_node()
    rclpy.shutdown()