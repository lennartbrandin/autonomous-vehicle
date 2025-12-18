import time
import cv2
from gaze_tracking import GazeTracking
import matplotlib.pyplot as plt

# --- Init gaze + webcam ---
gaze = GazeTracking()
webcam = cv2.VideoCapture(0)

# --- Paramètres de commande ---
ACC_MIN = -1000.0  # clamp minimal (freinage très fort)
ACC_MAX =  1000.0  # clamp max (forte accélération)
ACC_START_BRAKE = -400.0  # en dessous : on commence à bien freiner
ACC_FREE_WHEEL = 0.0      # roue libre

# deadzone autour du centre (petits mouvements -> pas de frein)
DEADZONE = 0.05
K_DECEL = 8000.0          # gain à tuner pour obtenir des valeurs ~[-400, 0]

def desired_acc_from_gaze(gaze):
    """
    Calcule une desired acceleration en fonction de l'écart du regard au centre.
    0 = roues libres, valeurs négatives = freinage, jusqu'à -1000.
    """
    h = gaze.horizontal_ratio()  # [0,1]
    if h is None:
        # si l’oeil n’est pas détecté, on peut choisir de ne pas freiner ou au contraire freiner
        return 0.0

    d = abs(h - 0.5)  # écart au centre [0, 0.5]

    if d < DEADZONE:
        return 0.0

    # on enlève la deadzone
    d_eff = d - DEADZONE
    # décélération quadratique, négative, clampée dans [ACC_MIN, ACC_FREE_WHEEL]
    acc = -K_DECEL * (d_eff ** 2)
    acc = max(ACC_MIN, min(ACC_FREE_WHEEL, acc))
    return acc


times = []
h_values = []
acc_values = []

start_time = time.time()

while True:
    ret, frame = webcam.read()
    if not ret:
        break

    gaze.refresh(frame)
    annotated_frame = gaze.annotated_frame()

    # temps relatif
    t = time.time() - start_time

    # ratio horizontal et vertical
    h = gaze.horizontal_ratio()
    v = gaze.vertical_ratio()

    ##
    #prendre 5 valeurs de h, faire la médiane pour lisser
    ##
    ##

    acc = desired_acc_from_gaze(gaze)

    times.append(t)
    h_values.append(h if h is not None else 0.5)  # on met centre si None
    acc_values.append(acc)

    # affichage à l'écran



    cv2.putText(annotated_frame, f"h_ratio: {0.5 if h is None else h:.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
    cv2.putText(annotated_frame, f"acc_des: {acc:.1f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    cv2.imshow("Driver Monitoring + Desired Acc", annotated_frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

webcam.release()
cv2.destroyAllWindows()

# --- Plot des résultats ---
plt.figure(figsize=(10,5))
plt.subplot(2,1,1)
plt.plot(times, h_values, label="horizontal_ratio")
plt.axhline(0.5, color='gray', linestyle='--', label="centre")
plt.ylabel("h_ratio")
plt.legend()
plt.grid(True)

plt.subplot(2,1,2)
plt.plot(times, acc_values, label="desired_acc", color='r')
plt.axhline(ACC_FREE_WHEEL, color='gray', linestyle='--', label="free wheels (0)")
plt.axhline(ACC_START_BRAKE, color='orange', linestyle='--', label="start braking (-400)")
plt.axhline(ACC_MIN, color='black', linestyle='--', label="slam brakes (-1000)")
plt.xlabel("time [s]")
plt.ylabel("desired acc")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
