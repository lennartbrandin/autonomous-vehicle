import time
import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Vector3, Point
from sklearn.linear_model import RANSACRegressor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


def dtype_to_fields(dtype):
    """
    This function is a AI written version to convert the numpy dtype to PointField list to be used in PointCloud2 message.
    """
    fields = []
    for name in dtype.names:
        np_field_type, np_field_offset = dtype.fields[name]
        pf = PointField()
        pf.name = name
        pf.offset = np_field_offset
        pf.count = 1

        if np.issubdtype(np_field_type, np.float32):
            pf.datatype = PointField.FLOAT32
        elif np.issubdtype(np_field_type, np.float64):
            pf.datatype = PointField.FLOAT64
        elif np.issubdtype(np_field_type, np.uint32):
            pf.datatype = PointField.UINT32
        elif np.issubdtype(np_field_type, np.uint16):
            pf.datatype = PointField.UINT16
        elif np.issubdtype(np_field_type, np.uint8):
            pf.datatype = PointField.UINT8
        elif np.issubdtype(np_field_type, np.int8):
            pf.datatype = PointField.INT8
        elif np.issubdtype(np_field_type, np.int16):
            pf.datatype = PointField.INT16
        elif np.issubdtype(np_field_type, np.int32):
            pf.datatype = PointField.INT32

        fields.append(pf)
    return fields


def get_type_dict(msg):
    # Hardcoded type dict from LiDAR message
    dtype_dict = {
        "names": ["x", "y", "z", "intensity", "ring", "col", "time", "clusterId"],
        "formats": [
            np.float32,
            np.float32,
            np.float32,
            np.uint8,
            np.uint8,
            np.uint16,
            np.uint16,
            np.uint16,
        ],
        "offsets": [
            0,
            4,
            8,
            16,
            17,
            18,
            20,
            22,
        ],  # Byte Size, dependant on LiDAR driver
        "itemsize": msg.point_step,
    }
    return dtype_dict


def publish_pointcloud(publisher, header, points):
    """Publish a PointCloud2 message from numpy array."""
    new_msg = PointCloud2()
    new_msg.header = header
    new_msg.height = 1
    new_msg.width = points.shape[0]
    new_msg.is_bigendian = False
    new_msg.is_dense = True  # We removed NaNs implicitly by filtering coordinates

    new_msg.fields = dtype_to_fields(points.dtype)

    # preserve the step sizes from the numpy array
    new_msg.point_step = int(points.itemsize)
    new_msg.row_step = new_msg.point_step * new_msg.width

    # Dump the numpy memory directly into the message
    new_msg.data = points.tobytes()

    publisher.publish(new_msg)


def read_lidar_fields(msg: PointCloud2):
    """Use custom functions to convert bytes to numpy array."""
    dtype_dict = get_type_dict(msg)
    points = np.frombuffer(msg.data, dtype=dtype_dict)
    return points


def time_func(func):
    """Decorator to time functions"""

    def wrapper(*args, **kwargs):
        time_start = time.time()
        result = func(*args, **kwargs)
        time_end = time.time()
        print(f"{func.__qualname__} took {time_end - time_start:.4f} seconds")
        return result

    return wrapper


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
    subscribe to /truncate_zone/LiDAR/around (Truncated PointCloud2)
    publish to /truncate_zone/LiDAR/ground_plane (PointCloud2)
    publish to /truncate_zone/LiDAR/ground_plane/plane (Marker)
    """

    def __init__(self):
        super().__init__("GroundPlane")
        self.log = self.get_logger()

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

    @time_func
    def listener_callback(self, msg: PointCloud2):
        points = read_lidar_fields(msg)
        self.log.debug(f"Received point cloud with {points.shape[0]} points.")

        # Find ground plane
        XY = np.vstack((points["x"], points["y"])).T
        Z = points["z"]
        step = 100  # Decrease number of points for RANSAC fitting
        self.ransac.fit(XY[::step], Z[::step])

        # Calculate errors
        Z_pred = self.ransac.predict(XY)

        errors = np.abs(Z - Z_pred)
        threshold = 0.3  # Meters

        truncate_mask = errors < threshold
        truncate_points = points[truncate_mask]

        publish_pointcloud(self.pub_ground, msg.header, truncate_points)


def main(args=None):
    rclpy.init(args=args)
    executor = rclpy.executors.MultiThreadedExecutor()
    zones = [
        ("interest", 0.0, 20.0, -10.0, 10.0, -2.0, 5.0),
        ("around", -50.0, 50.0, -50.0, 50.0, -10.0, 10.0),
        ("ground", -50.0, 50.0, -50.0, 50.0, -3.0, -1.0),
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
