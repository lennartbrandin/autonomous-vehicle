# -*- coding: utf-8 -*-

import os
import csv
import time
import math

import cv2
import numpy as np
import joblib

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Point

from InnerPercept.gaze_tracking.gaze_tracking import GazeTracking


# =========================
# Driver state (binaire + précis optionnel)
# =========================
class PreciseDriverState:
    NORMAL = 0
    DISTRACTED = 1
    TIRED = 2
    ASLEEP = 3
    LOOKING_AWAY = 4


TIRE_THRESHOLD = 3.6
ASLEEP_THRESHOLD = 7.2
GAZE_SCORE_THRESHOLD = 8.6


def classify_driver_state(blinking_hz: float, away_hz: float):
    """
    Retourne:
      - state_bin: 0 = NORMAL, 1 = NOT_NORMAL
      - state_precise: PreciseDriverState.*
    """
    state_bin = 0
    state_precise = PreciseDriverState.NORMAL

    if blinking_hz > TIRE_THRESHOLD:
        state_precise = PreciseDriverState.TIRED
        state_bin = 1
    if blinking_hz > ASLEEP_THRESHOLD:
        state_precise = PreciseDriverState.ASLEEP
        state_bin = 1

    if away_hz > GAZE_SCORE_THRESHOLD:
        state_precise = PreciseDriverState.LOOKING_AWAY
        state_bin = 1

    return state_bin, state_precise


# =========================
# Turn classifier (LogReg) helpers
# =========================
def predict_turn(model, scaler, pupil_h_ratio: float, head_yaw: float, threshold: float = 0.5):
    X = np.array([[pupil_h_ratio, head_yaw]], dtype=np.float32)
    X_scaled = scaler.transform(X)
    prob = float(model.predict_proba(X_scaled)[0][1])
    label = int(prob >= threshold)
    return label, prob


# =========================
# Optional: training CSV writer
# =========================

COLLECT_TRAINING = True
TRAIN_FILE = "train_data.csv"


def ensure_train_file():
    if not os.path.exists(TRAIN_FILE):
        with open(TRAIN_FILE, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["pupil_h_ratio", "head_yaw", "label"])


def fill_training_file(h, y, label):
    ensure_train_file()
    with open(TRAIN_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([h, y, label])


# =========================
# ROS2 Node
# =========================
class GazeNode(Node):
    """
    Publie un geometry_msgs/Point sur /gaze/point :
      - x = driver_state binaire (0 normal, 1 pas normal)
      - y = intention de tourner (0 non, 1 oui)
      - z = probabilité (optionnel, ici prob du classifieur)
    """

    def __init__(self):
        super().__init__("gaze_node")

        self.gaze = GazeTracking()

        # Sub / Pub
        self.subscription = self.create_subscription(
            CompressedImage,
            "/mako/image_raw/compressed",
            self.image_callback,
            10,
        )
        self.publisher = self.create_publisher(Point, "/gaze/point", 10)

        # Load model + scaler
        self.model = joblib.load("turn_classifier.pkl")
        self.scaler = joblib.load("scaler.pkl")

        # Driver state counters
        self.blinking_count = 0
        self.away_count = 0
        self.time_window = 5.0
        self.last_state_time = time.time()
        self.state_bin = 0
        self.state_precise = PreciseDriverState.NORMAL

        # Filtering (IIR low-pass / EMA)
        self.alpha = 0.4
        self.h_prev = None
        self.y_prev = None

        # Turn decision smoothing (optionnel)
        self.use_temporal_turn_decision = True
        self.turn_buffer = []
        self.turn_window = 60  # ~60 frames si ~30 FPS => ~2s
        self.turn_min_ones = 45  # ex: 45/60 frames positives

        self.start_time = time.time()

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

        # Met à jour état + décision tourner, puis publie
        state_bin, turn_label, turn_prob, annotated = self.analyse_and_annotate(frame)

        # Publish Point: x=state, y=turn, z=prob
        pt = Point()
        pt.x = float(state_bin)
        pt.y = float(turn_label)
        pt.z = float(turn_prob)
        self.publisher.publish(pt)

        # --- Affichage ---
        cv2.imshow("Driving monitoring", annotated)
        cv2.waitKey(1)

    def analyse_and_annotate(self, frame):
        """
        Retourne:
          state_bin (0/1), turn_label (0/1), turn_prob, annotated_frame
        """
        t = time.time() - self.start_time

        # ---- Update blink / away counters ----
        if self.gaze.is_blinking():
            self.blinking_count += 1
        if not self.gaze.is_center():
            self.away_count += 1

        # ---- Update driver state every time_window ----
        now = time.time()
        if now - self.last_state_time >= self.time_window:
            blinking_hz = self.blinking_count / self.time_window
            away_hz = self.away_count / self.time_window

            self.state_bin, self.state_precise = classify_driver_state(blinking_hz, away_hz)

            self.get_logger().info(
                f"time={t:.2f}s blink={blinking_hz:.2f}Hz away={away_hz:.2f}Hz "
                f"state_bin={self.state_bin} state_precise={self.state_precise}"
            )

            self.blinking_count = 0
            self.away_count = 0
            self.last_state_time = now

        # ---- Read features ----
        h = self.gaze.horizontal_ratio()
        head_pose = self.gaze.get_head_pose()  # ton get_head_pose() retourne dict yaw/pitch/roll
        yaw = None
        if head_pose is not None :
            yaw = head_pose[0]

        # Fallbacks si None
        if h is None:
            h = self.h_prev if self.h_prev is not None else 0.5
        if yaw is None:
            yaw = self.y_prev if self.y_prev is not None else 0.0

        # ---- Low-pass IIR (EMA) ----
        if self.h_prev is None:
            self.h_prev = h
        if self.y_prev is None:
            self.y_prev = yaw

        h_f = self.alpha * self.h_prev + (1.0 - self.alpha) * h
        y_f = self.alpha * self.y_prev + (1.0 - self.alpha) * yaw

        if COLLECT_TRAINING:
            fill_training_file(h_f, y_f, label=1)

        self.h_prev = h_f
        self.y_prev = y_f

        # ---- Predict turn intent ----
        raw_label, prob = predict_turn(self.model, self.scaler, h_f, y_f, threshold=0.5)

        if self.use_temporal_turn_decision:
            self.turn_buffer.append(raw_label)
            if len(self.turn_buffer) > self.turn_window:
                self.turn_buffer = self.turn_buffer[-self.turn_window :]

            # décision stable: majorité forte sur fenêtre
            turn_label = 1 if (len(self.turn_buffer) == self.turn_window and
                               sum(self.turn_buffer) >= self.turn_min_ones) else 0
        else:
            turn_label = raw_label

        # ---- Build annotated frame ----
        annotated = self.gaze.annotated_frame()  
        if annotated is None:
            annotated = frame.copy()

        # Pupils coords (debug)
        left_pupil = self.gaze.pupil_left_coords()
        right_pupil = self.gaze.pupil_right_coords()

        cv2.putText(
            annotated, f"Left pupil: {left_pupil}", (10, 120),
            cv2.FONT_HERSHEY_DUPLEX, 0.7, (147, 58, 31), 1
        )
        cv2.putText(
            annotated, f"Right pupil: {right_pupil}", (10, 145),
            cv2.FONT_HERSHEY_DUPLEX, 0.7, (147, 58, 31), 1
        )

        # Display filtered features
        cv2.putText(
            annotated, f"h_ratio(filt): {h_f:.3f}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2
        )
        cv2.putText(
            annotated, f"yaw(filt): {y_f:.2f}", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2
        )

        # Driver state text
        state_bin_text = "NORMAL" if self.state_bin == 0 else "NOT_NORMAL"
        cv2.putText(
            annotated, f"Driver state: {state_bin_text} ({self.state_bin})", (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
        )

        # Turn intent text
        turn_text = "TURN" if raw_label == 1 else "NO_TURN"
        cv2.putText(
            annotated, f"Turn intent: {turn_text} ({turn_label})  p={prob:.2f}", (10, 180),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )

        return self.state_bin, raw_label, prob, annotated # surement à modifier 


def main(args=None):
    rclpy.init(args=args)
    node = GazeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
