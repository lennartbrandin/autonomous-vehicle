"""
Demonstration of the GazeTracking library.
Check the README.md for complete documentation.
"""

import cv2
from gaze_tracking import GazeTracking
import time
import matplotlib.pyplot as plt
import numpy as np
import joblib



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


def predict_turn(pupil_h_ratio, head_yaw):
    X = np.array([[pupil_h_ratio, head_yaw]])
    X_scaled = scaler.transform(X)
    prob = model.predict_proba(X_scaled)[0][1]
    label = int(prob > 0.5)
    return label, prob

#initialize gaze tracking and webcam

gaze = GazeTracking()
webcam = cv2.VideoCapture(0)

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

while True:
    # We get a new frame from the webcam
    _, frame = webcam.read()

    # We send this frame to GazeTracking to analyze it
    gaze.refresh(frame)

    frame = gaze.annotated_frame()

    # temps relatif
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
    
    label, prob = predict_turn(h, y)
    

    #si label = 1 pendant plus de seuil temps, mettre "decision" à 1 et afficher "Turning Right"
    if label == 1 and len(decisions_buffer) > 600 and sum(decisions_buffer[-600:]) > 500:
        decision = 1

    decisions_buffer.append(decision)

    # --- Affichage ---
    state_names = ["NORMAL", "DISTRACTED", "TIRED", "ASLEEP", "LOOKING_AWAY"]
    state_text = state_names[state]

    cv2.putText(frame, f"State: {state_text}", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


    cv2.imshow("Driving monitoring", frame)

    if cv2.waitKey(1) == 27:
        break
   
webcam.release()
cv2.destroyAllWindows()

#afficher sur les meme graphes h bruité et y bruité
# --- Plot des résultats ---
plt.figure(figsize=(10,5))
plt.subplot(2,1,1)
plt.plot(times, h_values, label="horizontal_ratio")
plt.axhline(0.5, color='gray', linestyle='--', label="centre")
plt.ylabel("h_ratio")
plt.legend()
plt.grid(True)

plt.subplot(2,1,1)
plt.plot(times, h_values_noisy, label="horizontal_ratio_noisy", color='orange', alpha=0.5)
plt.axhline(0.5, color='gray', linestyle='--', label="centre")
plt.ylabel("h_ratio")
plt.legend()
plt.grid(True)

plt.subplot(2,1,2)
plt.plot(times, y_values, label="head_yaw", color='orange')
plt.ylabel("head_yaw")
plt.legend()
plt.grid(True)

plt.subplot(2,1,2)
plt.plot(times, y_values_noisy, label="head_yaw_noisy", color='green', alpha=0.5)
plt.ylabel("head_yaw") 
plt.legend()
plt.grid(True)

#plot decision as well
#plt.subplot(2,1,2)
#plt.plot(times, decisions_buffer, label="turning_decision", color='red')
#plt.ylabel("turning_decision")
#plt.legend()
#plt.grid(True)

plt.tight_layout()
plt.show()