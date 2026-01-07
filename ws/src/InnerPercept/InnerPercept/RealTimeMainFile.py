import csv
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
import os
from geometry_msgs.msg import Point 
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
        self.publisher=self.create_publisher(Point, "/gaze/point", 10)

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
        
        analyse(self.gaze)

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
        cv2.waitKey(1)

#à faire une seule fois au début
TRAIN_FILE = "train_data.csv"

# Créer le fichier avec en-tête s'il n'existe pas
if not os.path.exists(TRAIN_FILE):
    with open(TRAIN_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pupil_h_ratio", "head_yaw", "label"])


#prendre le modèle et le scaler
model = joblib.load("turn_classifier.pkl")
scaler = joblib.load("scaler.pkl")

#precise driver state est utilisé pour des retours plus détaillés sur l'état du conducteur
#state 0: NORMAL et 1: (pas normal) pour l'usage principal dans notre projet


class preciseDriverState:
    NORMAL = 0
    DISTRACTED = 1
    TIRED = 2
    ASLEEP = 3
    LOOKING_AWAY = 4

TIRE_THRESHOLD = 3.6   
ASLEEP_THRESHOLD = 7.2 
GAZE_SCORE_THRESHOLD = 8.6

def classify_driver_state(blinkingfrequency, away_frequency):
    state = 0 # NORMAL
    preciseState = preciseDriverState.NORMAL

    # Fatigue / somnolence (les yeux fermés)
    if blinkingfrequency > TIRE_THRESHOLD:
        preciseState = preciseDriverState.TIRED
        state = 1 # pas NORMAL
    if blinkingfrequency > ASLEEP_THRESHOLD:
        preciseState= preciseDriverState.ASLEEP
        state = 1 # pas NORMAL

    # Regard hors route (il n'est pas concentré sur la route)
    if away_frequency > GAZE_SCORE_THRESHOLD:
        preciseState = preciseDriverState.LOOKING_AWAY
        state = 1 # pas NORMAL

    return state

def write_training_sample(h, y, label):
    with open("train_data.csv", mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([h, y, label])

def predict_turn(pupil_h_ratio, head_yaw):
    X = np.array([[pupil_h_ratio, head_yaw]])
    X_scaled = scaler.transform(X)
    prob = model.predict_proba(X_scaled)[0][1]
    label = int(prob > 0.5)
    return label, prob

blinking_frequency = 0
away_frequency = 0
time_window = 5.0

times = []
h_values = []
y_values = []
h_values_noisy = []
y_values_noisy = []
decision = 0
decisions_buffer = []
start_time = last_time = time.time()
alpha = 0.4  # coefficient de lissage
state = 0

def main(args=None):
    

    rclpy.init(args=args)
    node = GazeNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

def analyse(gaze):
    # Implémenter l'analyse du regard ici
    # temps relatif
    frame = gaze.annotated_frame()
    t = time.time() - start_time

    # mise à jour des fréquences toutes les secondes
    if gaze.is_blinking():
        blinking_frequency += 1
    if not gaze.is_center():
        away_frequency += 1
    
    #après un temps donné on appelle la fonction de classification et on réinitialise les compteurs
    
    if time.time() - last_time > time_window:
        last_time = time.time()
        state = classify_driver_state(blinking_frequency / time_window, away_frequency / time_window)
        print(f"time: {t:.2f}s, blinking freq: {blinking_frequency / time_window:.2f} Hz, away freq: {away_frequency / time_window:.2f} Hz")    
        print(f"Driver state: {state}") 
        #print("Nombre de mésures "+ str(len(h_values)))
        blinking_frequency = 0
        away_frequency = 0

    # ratio horizontal et vertical
    
    h = gaze.horizontal_ratio()
    head_pose = gaze.get_head_pose()
    #prendre la valeur précedente de yaw si None

    y = head_pose[0] if head_pose is not None else (y_values[-1] if len(y_values) > 0 else 0.0)
    times.append(t)

    #prendre la valeur précédente de h si None
    h = h if h is not None else (h_values[-1] if len(h_values) > 0 else 0.5)
    h_values_noisy.append(h)
    y_values_noisy.append(y)

    # lissage (filtre passe-bas, alpha entre 0 et 1,RII plus adapté pour temps réel)
    h = (alpha) * (h_values[-1] if len(h_values) > 0 else h) + (1-alpha) * h
    y = (alpha) * (y_values[-1] if len(y_values) > 0 else y) + (1-alpha) * y
    h_values.append(h) 
    y_values.append(y) 

    """  #--- Enregistrement des données pour apprentissage --- à faire seulement lors de la collecte de données
    #mettre 1 si le conducteur tourne à droite, 0 sinon
    write_training_sample(h, y, l=1)

    """
    #--- Prédiction de tournage à droite --- décommenté l'un ou l'autre des blocs selon l'usage voulu
    
    """label, prob = predict_turn(h, y)
    

    #si label = 1 pendant plus de seuil temps, mettre "decision" à 1 et afficher "Turning Right"
    if label == 1 and len(decisions_buffer) > 600 and sum(decisions_buffer[-600:]) > 500:
        decision = 1

    decisions_buffer.append(decision)
    """

    # --- Affichage ---
    state_names = ["NORMAL", "DISTRACTED"]
    state_text = state_names[state]

    cv2.putText(frame, f"State: {state_text}", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


    cv2.imshow("Driving monitoring", frame)

