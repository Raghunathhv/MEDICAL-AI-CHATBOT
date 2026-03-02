import cv2
import numpy as np
import mediapipe as mp
from collections import deque



# ================== INITIALIZATION ==================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Colors (BGR)
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
color_index = 0

# Drawing points
points = [deque(maxlen=1024)]
thickness = 5

# ================== CANVAS ==================
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

# ================== WEBCAM ==================
cap = cv2.VideoCapture(0)

# ================== MAIN LOOP ==================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Draw toolbar
    cv2.rectangle(frame, (0, 0), (640, 50), (50, 50, 50), -1)
    cv2.putText(frame, "CLEAR", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(frame, "BLUE", (140, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
    cv2.putText(frame, "GREEN", (260, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.putText(frame, "RED", (400, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_finger = hand_landmarks.landmark[8]
            x = int(index_finger.x * w)
            y = int(index_finger.y * h)

            # Toolbar interaction
            if y < 50:
                if 0 < x < 120:
                    points = [deque(maxlen=1024)]
                    canvas[:] = 0
                elif 120 < x < 240:
                    color_index = 0
                elif 240 < x < 360:
                    color_index = 1
                elif 360 < x < 480:
                    color_index = 2

            else:
                points[-1].appendleft((x, y))

    else:
        points.append(deque(maxlen=1024))

    # Draw lines
    for i in range(len(points)):
        for j in range(1, len(points[i])):
            if points[i][j - 1] is None or points[i][j] is None:
                continue
            cv2.line(canvas, points[i][j - 1], points[i][j], colors[color_index], thickness)

    # Merge canvas and frame
    frame = cv2.add(frame, canvas)

    cv2.imshow("Air Canvas", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================== CLEANUP ==================
cap.release()
cv2.destroyAllWindows()
