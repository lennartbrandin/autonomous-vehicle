import time
import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Vector3, Point

class LiDARTruncateZoneNode(Node):
    def __init__(self, name, x1, x2, y1, y2, z1, z2):
        assert x1 < x2 and y1 < y2 and z1 < z2, "Invalid zone coordinates"
        self.bounds = ((x1, x2), (y1, y2), (z1, z2))
        super().__init__(name)
        self.log = self.get_logger()
        self.log.info(f"LiDAR Truncate Zone Node {name} has been started.")
        self.subscription = self.create_subscription(
            PointCloud2, "/points", self.listener_callback, 10
        )
        self.pub_zone = self.create_publisher(PointCloud2, f"/truncate_zone/LiDAR/{name}", 10)
        self.pub_box = self.create_publisher(Marker, f"/truncate_zone/LiDAR/{name}/box", 10)
        self.create_timer(4, self.draw_box)
        
        self.get_logger().info("Subscribed to /points")

    def listener_callback(self, msg: PointCloud2):
        time_start = time.time()
        point_generator = pc2.read_points_numpy(
            msg, field_names=("x", "y", "z"),
            skip_nans=True
        )
        points = np.array(list(point_generator))
        for i in range(3):
            points = points[(points[:, i] >= self.bounds[i][0]) & (points[:, i] <= self.bounds[i][1])]
        
        truncated_msg = pc2.create_cloud_xyz32(
            header=msg.header,
            points=points
        )
        self.pub_zone.publish(truncated_msg)
        self.log.info(f"Published truncated point cloud with {points.shape[0]} points.")
        time_end = time.time()
        self.log.info(f"Truncation processing time: {time_end - time_start:.4f} seconds")

    def draw_box(self):
        box = Marker()
        box.type = Marker.CUBE
        box.id = 0
        box.header.frame_id = "pandora"
        box.header.stamp = self.get_clock().now().to_msg()

        pos = [(a[1] + a[0])/2 for a in self.bounds]
        box.pose.position = Point(x=pos[0], y=pos[1], z=pos[2])
        
        scale = [(a[1] - a[0]) for a in self.bounds]
        box.scale = Vector3(x=scale[0], y=scale[1], z=scale[2])

        self.pub_box.publish(box)

def main(args=None):
    rclpy.init(args=args)
    executor = rclpy.executors.MultiThreadedExecutor()
    zones = [
        ("interest", 0., 20.0, -10.0, 10.0, -2.0, 5.0),
        ("around", -50.0, 50.0, -50.0, 50.0, -10.0, 10.0)
    ]
    for zone in zones:
        node = LiDARTruncateZoneNode(*zone)
        executor.add_node(node)
    executor.spin()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
