#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
import sys
import termios
import tty


class FakeGazeNode(Node):
    def __init__(self):
        super().__init__('fake_gaze_node')
        self.pub = self.create_publisher(Int32, '/fake_gaze', 10)
        
        # Set up terminal for raw input
        self.old_settings = termios.tcgetattr(sys.stdin)
        tty.setraw(sys.stdin.fileno())
        
        # Create a timer to check for keyboard input
        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info('Listening for arrow keys: LEFT=-1, UP=0, RIGHT=1')

    def timer_callback(self):
        try:
            # Non-blocking check for input
            import select
            if select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.read(1)
                
                # Handle escape sequences for arrow keys
                if key == '\x1b':  # Escape sequence
                    next_chars = sys.stdin.read(2)
                    if next_chars == '[A':  # Up arrow
                        self.publish_gaze(0)
                    elif next_chars == '[D':  # Left arrow
                        self.publish_gaze(-1)
                    elif next_chars == '[C':  # Right arrow
                        self.publish_gaze(1)
        except Exception as e:
            self.get_logger().error(f'Error reading keyboard: {e}')

    def publish_gaze(self, value):
        msg = Int32()
        msg.data = value
        self.pub.publish(msg)
        direction = {-1: 'LEFT', 0: 'CENTER', 1: 'RIGHT'}[value]
        self.get_logger().info(f'Publishing fake gaze value: {value} ({direction})')

    def destroy_node(self):
        # Restore terminal settings
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)
        super().destroy_node()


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
