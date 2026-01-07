import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend to avoid display errors in head

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


def time_func(func):
    """Decorator to time functions"""

    def wrapper(*args, **kwargs):
        time_start = time.time()
        result = func(*args, **kwargs)
        time_end = time.time()
        print(f"{func.__qualname__} took {time_end - time_start:.4f} seconds")
        return result

    return wrapper


class TentacleSolver(Node):
    def __init__(self):
        # ROS Node setup
        super().__init__("Tentacle_Solver")
        self.log = self.get_logger()

        qos_policy = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,  # Matches standard LiDAR output
            history=HistoryPolicy.KEEP_LAST,
            depth=1,  # Keep only most recent
        )

        # Publisher for the BEST trajectory (The Marker)
        self.pub_traj = self.create_publisher(Marker, "/navigation/best_tentacle", 10)

        self.subscription = self.create_subscription(
            PointCloud2,
            "/truncate_zone/LiDAR/ground_plane",
            self.listener_callback,
            qos_policy,
        )
        self.create_tentacles()
        self.log.info("Tentacle Solver Node has been started.")

        self.car_radius = 1.0  # meters

    def create_tentacles(self):
        self.num_tentacles = 6
        self.tentacles_angles = np.linspace(-np.pi / 4, np.pi / 4, self.num_tentacles)

        # simulate all trajectories for time horizon
        speed = 4.0  # m/s
        time_horizon = 5.0  # seconds
        self.trajectories = self.tentacles_trajectories(
            speed, self.tentacles_angles, time_horizon
        )

    def tentacles_trajectories(self, speed, tentacles_angles, time_horizon):
        time_steps = np.linspace(0, time_horizon, num=50)  # 50 time steps
        trajectories = []
        for angle in tentacles_angles:
            x_traj = speed * time_steps * np.cos(angle)
            y_traj = speed * time_steps * np.sin(angle)
            traj = np.vstack((x_traj, y_traj)).T  # shape (50, 2)
            trajectories.append(traj)
        return trajectories

    @time_func
    def plot_tentacle(self, trajectory, points):
        plt.figure()
        colors = plt.cm.viridis(np.linspace(0, 1, self.num_tentacles))
        # Plot all
        for i, traj in enumerate(self.trajectories):
            plt.plot(traj[:, 0], traj[:, 1], color=colors[i], alpha=0.3)
        # Plot best
        plt.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color="b",
            linewidth=2,
            label="Best Tentacle",
        )
        # Plot radi of points in best
        for p in trajectory:
            circle = plt.Circle(
                (p[0], p[1]), self.car_radius, color="b", fill=False, alpha=0.1
            )
            plt.gca().add_artist(circle)
        if points is not None:
            plt.scatter(points[:, 0], points[:, 1], c="r", s=1)
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.axis("equal")
        plt.grid()
        plt.savefig("tentacle_trajectories.png")
        plt.close()
        self.log.info(
            "Tentacle trajectories plotted and saved to 'tentacle_trajectories.png'."
        )

    def draw_best_tentacle(self, trajectory_points):
        """
        Publishes a LINE_STRIP marker for the chosen trajectory.
        """
        marker = Marker()
        marker.header.frame_id = "pandora"
        marker.header.stamp = self.get_clock().now().to_msg()

        marker.ns = "tentacles"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD

        # Line Width
        marker.scale.x = 0.1

        # Color (Green)
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        # Lifetime (slightly longer than callback rate to prevent flickering)
        marker.lifetime = rclpy.duration.Duration(seconds=1.5).to_msg()

        # Convert numpy points to ROS Points
        for pt in trajectory_points:
            p = Point()
            p.x = float(pt[0])
            p.y = float(pt[1])
            p.z = 0.0  # Assuming flat ground for visualization
            marker.points.append(p)

        self.pub_traj.publish(marker)

    @time_func
    def listener_callback(self, msg: PointCloud2):
        points = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)

        score = np.zeros(len(self.trajectories))
        for i, traj in enumerate(self.trajectories):
            for point in points:
                dists = np.linalg.norm(traj - point[:2], axis=1)
                if np.any(dists < self.car_radius):  # threshold distance
                    score[i] += 1
        best_tentacle = np.argmax(score)
        self.plot_tentacle(self.trajectories[best_tentacle], points)
        self.log.info(
            f"Best tentacle index: {best_tentacle} with score: {score[best_tentacle]}"
        )
        self.draw_best_tentacle(self.trajectories[best_tentacle])


def main(args=None):
    rclpy.init(args=args)
    tentacle_solver = TentacleSolver()
    rclpy.spin(tentacle_solver)
    tentacle_solver.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
