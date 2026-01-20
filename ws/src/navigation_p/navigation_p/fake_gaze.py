#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
import sys
import termios
import signal


class FakeGazeNode(Node):
    def __init__(self):
        super().__init__('fake_gaze_node')
        # Publish mock gaze output matching RealTimeMainFile.GazeNode: Point(x=state, y=turn, z=prob)
        self.pub = self.create_publisher(Point, '/gaze/point', 10)
        
        # Set up terminal for raw-like input but keep ISIG enabled
        # so Ctrl-C still generates SIGINT.
        self.stdin_fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.stdin_fd)
        new_settings = termios.tcgetattr(self.stdin_fd)
        # local flags: disable ECHO and ICANON (canonical mode), keep ISIG
        lflag = new_settings[3]
        lflag = lflag & ~termios.ECHO & ~termios.ICANON
        new_settings[3] = lflag
        # control chars: return after each byte
        try:
            new_settings[6][termios.VMIN] = 1
            new_settings[6][termios.VTIME] = 0
        except Exception:
            pass
        termios.tcsetattr(self.stdin_fd, termios.TCSADRAIN, new_settings)
        
        # Create a timer to check for keyboard input
        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info('Listening for arrow keys: LEFT=left, UP=center, RIGHT=right')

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
        """
        Publish a mock `geometry_msgs/Point` with:
          x = driver_state (0 normal, 1 not normal)
          y = turn intent (0 no, 1 yes)
          z = probability/confidence
        Mapping:
          - Up (0): center/no-turn, low prob
          - Left (-1) or Right (1): simulate a turn intent with high prob
        """
        pt = Point()

        if value == 0:
            pt.x = 0.0  # normal
            pt.y = 0.0  # center / no direction
            pt.z = 0.05  # low confidence
        else:
            pt.x = 0.0  # normal driver state
            pt.y = float(value)  # direction: -1 left, 1 right
            pt.z = 0.85  # high confidence

        self.pub.publish(pt)
        desc = 'CENTER' if value == 0 else ('LEFT' if value == -1 else 'RIGHT')
        self.get_logger().info(f'Publishing mock gaze Point: state={pt.x} turn={pt.y} prob={pt.z:.2f} ({desc})')

    def destroy_node(self):
        # Restore terminal settings
        try:
            termios.tcsetattr(self.stdin_fd, termios.TCSADRAIN, self.old_settings)
        except Exception:
            # best-effort restore
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = FakeGazeNode()
    # Handle SIGINT to ensure terminal is restored and formatting is correct
    def _handle_sigint(signum, frame):
        try:
            # Print extra newlines so other programs' output lines up nicely
            sys.stdout.write("\n\n")
            sys.stdout.flush()
        except Exception:
            pass
        try:
            node.get_logger().info('SIGINT received, shutting down fake_gaze_node')
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sigint)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        try:
            sys.stdout.write("\n\n")
            sys.stdout.flush()
        except Exception:
            pass
        try:
            node.get_logger().info('KeyboardInterrupt caught, shutting down fake_gaze_node')
        except Exception:
            pass
    finally:
        try:
            sys.stdout.write("\n\n")
            sys.stdout.flush()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
