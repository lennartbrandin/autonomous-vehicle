import numpy as np
from sklearn.linear_model import RANSACRegressor

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Vector3, Point
from std_msgs.msg import Float32

from vehicle_utils.wrappers import time_func
from vehicle_utils.pointcloud2 import read_lidar_fields, publish_pointcloud
from rcl_interfaces.msg import SetParametersResult


class FilterPointCloud(Node):
    """Publish a filtered point cloud"""

    def __init__(self, name, x1, x2, y1, y2, z1, z2, intensity1=0, intensity2=255):
        assert x1 < x2 and y1 < y2 and z1 < z2, "Invalid zone coordinates"
        assert intensity1 < intensity2, "Invalid intensity range"
        self.bounds = ((x1, x2), (y1, y2), (z1, z2))
        self.intensity_range = (intensity1, intensity2)

        # ROS Node setup
        super().__init__(f"FilterPointCloud_{name}")
        self.log = self.get_logger()
        self.log.info(f"Filter Point Cloud Node {name} has been started.")
        self.subscription = self.create_subscription(
            PointCloud2, "/points", self.listener_callback, 10
        )
        self.pub_zone = self.create_publisher(
            PointCloud2, f"/truncate_zone/LiDAR/{name}", 10
        )
        self.pub_box = self.create_publisher(
            Marker, f"/truncate_zone/LiDAR/{name}/box", 10
        )
        # Publisher to expose the adaptive intensity threshold for monitoring
        self.intensity_thr_pub = self.create_publisher(Float32, f"/truncate_zone/LiDAR/{name}/intensity_threshold", 10)
        self.create_timer(4, self.draw_box)

        # Adaptive intensity threshold parameters (tunable via ROS params)
        self.intensity_percentile = float(self.declare_parameter("intensity_percentile", 35.0).value)
        self.intensity_smooth_alpha = float(self.declare_parameter("intensity_smooth_alpha", 0.2).value)
        self.intensity_min = float(self.declare_parameter("intensity_min", float(intensity1)).value)
        self.intensity_max = float(self.declare_parameter("intensity_max", float(intensity2)).value)
        self._intensity_thr = None

        # support runtime updates for intensity params
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.get_logger().debug("Subscribed to /points")

    @time_func
    def listener_callback(self, msg: PointCloud2):
        points = read_lidar_fields(msg)
        (x1, x2), (y1, y2), (z1, z2) = self.bounds

        # First do geometric truncation (no intensity) to compute a local intensity distribution
        geom_mask = (
            (points["x"] >= x1)
            & (points["x"] <= x2)
            & (points["y"] >= y1)
            & (points["y"] <= y2)
            & (points["z"] >= z1)
            & (points["z"] <= z2)
        )

        if not np.any(geom_mask):
            # nothing in region
            self.log.debug("No points in geometry-truncated region.")
            return

        # Work on geometry-truncated subset for intensity estimation
        geom_points = points[geom_mask]

        # Adaptive intensity: always enabled
        intens = geom_points["intensity"]
        if intens.size == 0:
            new_thr = self.intensity_min
        else:
            # percentile is robust to global shifts; small p picks darker values
            new_thr = float(np.percentile(intens, float(self.intensity_percentile)))
            new_thr = float(np.clip(new_thr, self.intensity_min, self.intensity_max))

        if self._intensity_thr is None:
            self._intensity_thr = new_thr
        else:
            a = float(self.intensity_smooth_alpha)
            self._intensity_thr = a * new_thr + (1.0 - a) * self._intensity_thr

        intensity_mask = geom_points["intensity"] <= self._intensity_thr

        truncated_points = geom_points[intensity_mask]
        
        publish_pointcloud(self.pub_zone, msg.header, truncated_points)

        # Publish the current smoothed intensity threshold for plotting/analysis
        self.intensity_thr_pub.publish(Float32(data=float(self._intensity_thr or 0)))

        self.log.debug(f"Published truncated point cloud with {truncated_points.shape[0]} points. threshold={self._intensity_thr:.2f}")

    def _on_set_parameters(self, params):
        for param in params:
            if param.name == 'intensity_percentile':
                try:
                    v = float(param.value)
                except Exception:
                    return SetParametersResult(successful=False, reason="'intensity_percentile' must be numeric")
                if not (0.0 <= v <= 100.0):
                    return SetParametersResult(successful=False, reason="'intensity_percentile' must be in [0,100]")
                self.intensity_percentile = v
            elif param.name == 'intensity_smooth_alpha':
                try:
                    v = float(param.value)
                except Exception:
                    return SetParametersResult(successful=False, reason="'intensity_smooth_alpha' must be numeric")
                if not (0.0 <= v <= 1.0):
                    return SetParametersResult(successful=False, reason="'intensity_smooth_alpha' must be in [0,1]")
                self.intensity_smooth_alpha = v
            elif param.name == 'intensity_min':
                try:
                    self.intensity_min = float(param.value)
                except Exception:
                    return SetParametersResult(successful=False, reason="'intensity_min' must be numeric")
            elif param.name == 'intensity_max':
                try:
                    self.intensity_max = float(param.value)
                except Exception:
                    return SetParametersResult(successful=False, reason="'intensity_max' must be numeric")
        return SetParametersResult(successful=True)

    def draw_box(self):
        box = Marker()
        box.type = Marker.CUBE
        box.id = 0
        box.header.frame_id = "pandora"
        box.header.stamp = self.get_clock().now().to_msg()

        pos = [(a[1] + a[0]) / 2 for a in self.bounds]
        box.pose.position = Point(x=pos[0], y=pos[1], z=pos[2])

        scale = [(a[1] - a[0]) for a in self.bounds]
        box.scale = Vector3(x=scale[0], y=scale[1], z=scale[2])

        self.pub_box.publish(box)


class GroundPlane(Node):
    """Find ground plane with RANSAC
    subscribe to /truncate_zone/LiDAR/ground_low_intensity (Truncated PointCloud2)
    publish to /truncate_zone/LiDAR/ground_plane (PointCloud2)
    publish to /truncate_zone/LiDAR/ground_plane/plane (Marker)
    """

    def __init__(self):
        super().__init__("GroundPlane")
        self.log = self.get_logger()

        # RANSAC random subsampling step size (only every `step` points are used)
        self.step = int(self.declare_parameter("step", 100).value)
        # `threshold` is the z-error threshold to keep points as ground (float)
        self.threshold = float(self.declare_parameter("threshold", 0.3).value) # Meters

        # Register parameter update callback to validate runtime changes
        self.add_on_set_parameters_callback(self._on_set_parameters)

        qos_policy = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,  # Matches standard LiDAR output
            history=HistoryPolicy.KEEP_LAST,
            depth=1,  # Keep only most recent
        )

        self.subscription = self.create_subscription(
            PointCloud2,
            "/truncate_zone/LiDAR/ground_low_intensity",
            self.listener_callback,
            qos_policy,
        )
        self.pub_ground = self.create_publisher(
            PointCloud2, "/truncate_zone/LiDAR/ground_plane", 10
        )
        self.ransac = RANSACRegressor(residual_threshold=0.5)

    def _on_set_parameters(self, params):
        for param in params:
            if param.name == "step":
                try:
                    val = int(param.value)
                    if val < 1:
                        raise ValueError("step must be >= 1")
                    self.step = val
                except Exception:
                    return SetParametersResult(successful=False, reason="'step' must be integer >= 1")
            elif param.name == "threshold":
                try:
                    self.threshold = float(param.value)
                except Exception:
                    return SetParametersResult(successful=False, reason="'threshold' must be a float")
            else:
                # ignore other params here
                continue
        return SetParametersResult(successful=True)

    @time_func
    def listener_callback(self, msg: PointCloud2):
        points = read_lidar_fields(msg)
        self.log.debug(f"Received point cloud with {points.shape[0]} points.")

        # Find ground plane
        XY = np.vstack((points["x"], points["y"])).T
        Z = points["z"]
        try:
            # Decrease number of points for RANSAC fitting
            self.ransac.fit(XY[::self.step], Z[::self.step])
        except ValueError as e:
            self.log.warning(f"Not enough samples for step={self.step}: {e}")
            # We could also ransac with smaller step, but the occurence is rather at step ~ 500
            return

        # Calculate errors
        Z_pred = self.ransac.predict(XY)

        errors = np.abs(Z - Z_pred)
        # Keep points close to predicted ground plane
        truncate_mask = errors < self.threshold
        truncate_points = points[truncate_mask]

        publish_pointcloud(self.pub_ground, msg.header, truncate_points)


def main(args=None):
    rclpy.init(args=args)
    executor = rclpy.executors.MultiThreadedExecutor()
    zones = [
        # ("interest", 0.0, 20.0, -10.0, 10.0, -2.0, 5.0),
        # ("around", -50.0, 50.0, -50.0, 50.0, -10.0, 10.0),
        # ("ground", -50.0, 50.0, -50.0, 50.0, -3.0, -1.0),
        (
            "ground_low_intensity",
            -50.0,
            50.0,
            -50.0,
            50.0,
            -3.5,
            -1.5,
            0,
            13,
        ),  # For RANSAC
    ]
    for zone in zones:
        node = FilterPointCloud(*zone)
        executor.add_node(node)

    ground_plane_node = GroundPlane()
    executor.add_node(ground_plane_node)
    executor.spin()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
