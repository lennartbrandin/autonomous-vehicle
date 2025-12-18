import rclpy
from rclpy.node import Node

from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np

from gaze_tracking import GazeTracking


class GazeNode(Node):

    def __init__(self):
        super().__init__("gaze_node")

        self.gaze = GazeTracking()

        self.subscription = self.create_subscription(
            CompressedImage,
            "/mako/image_color/compressed",
            self.image_callback,
            10
        )

        self.get_logger().info("GazeNode lancé, en attente d'images caméra…")


    def image_callback(self, msg: CompressedImage):
        # --- Décompression de l'image ---
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            self.get_logger().warn("Image reçue mais frame vide")
            return

        # --- Analyse GazeTracking ---
        self.gaze.refresh(frame)
        frame = self.gaze.annotated_frame()

        text = ""
        if self.gaze.is_blinking():
            text = "Blinking"
        elif self.gaze.is_right():
            text = "Looking right"
        elif self.gaze.is_left():
            text = "Looking left"
        elif self.gaze.is_center():
            text = "Looking center"

        cv2.putText(
            frame, text, (90, 60),
            cv2.FONT_HERSHEY_DUPLEX, 1.6, (147, 58, 31), 2
        )

        left_pupil = self.gaze.pupil_left_coords()
        right_pupil = self.gaze.pupil_right_coords()

        cv2.putText(
            frame, f"Left pupil:  {left_pupil}",
            (90, 130), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1
        )
        cv2.putText(
            frame, f"Right pupil: {right_pupil}",
            (90, 165), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1
        )

        # --- Affichage ---
        cv2.imshow("Gaze Tracking (ROS2)", frame)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = GazeNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

