import numpy as np
from sklearn.linear_model import RANSACRegressor

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Vector3, Point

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
        self.create_timer(4, self.draw_box)

        self.get_logger().debug("Subscribed to /points")

    def listener_callback(self, msg: PointCloud2):
        points = read_lidar_fields(msg)

        (x1, x2), (y1, y2), (z1, z2) = self.bounds
        (intensity1, intensity2) = self.intensity_range
        mask = (
            (points["x"] >= x1)
            & (points["x"] <= x2)
            & (points["y"] >= y1)
            & (points["y"] <= y2)
            & (points["z"] >= z1)
            & (points["z"] <= z2)
            & (points["intensity"] >= intensity1)
            & (points["intensity"] <= intensity2)
        )
        truncated_points = points[mask]

        publish_pointcloud(self.pub_zone, msg.header, truncated_points)

        self.log.debug(
            f"Published truncated point cloud with {points.shape[0]} points."
        )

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
            10,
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
