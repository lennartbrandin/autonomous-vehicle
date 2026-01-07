#!/usr/bin/env python3

import random
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32


class FakeGazeNode(Node):
    def __init__(self):
        super().__init__('fake_gaze_node')
        self.pub = self.create_publisher(Int32, '/fake_gaze', 10)
        # 1 Hz timer
        self.timer = self.create_timer(1.0, self.timer_callback)

    def timer_callback(self):
        msg = Int32()
        msg.data = random.randint(-1, 1)  # -1 left, 0 center, 1 right
        self.pub.publish(msg)
        self.get_logger().info(f'Publishing fake gaze value: {msg.data}')


def main():
    rclpy.init()
    node = FakeGazeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
