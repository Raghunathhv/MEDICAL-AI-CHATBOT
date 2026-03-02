import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import math

# =========================
# Initialize drawing points
# =========================
bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]

blue_index = 0
green_index = 0
red_index = 0
yellow_index = 0

# Colors (BGR)
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
colorIndex = 0

# =========================
# Paint Window
# =========================
paintWindow = np.ones((471, 636, 3), dtype=np.uint8) * 255


def draw_buttons(img):
    cv2.rectangle(img, (40, 1), (140, 65), (0, 0, 0), 2)
    cv2.rectangle(img, (160, 1), (255, 65), (255, 0, 0), 2)
    cv2.rectangle(img, (275, 1), (370, 65), (0, 255, 0), 2)
    cv2.rectangle(img, (390, 1), (485, 65), (0, 0, 255), 2)
    cv2.rectangle(img, (505, 1), (600, 65), (0, 255, 255), 2)

    cv2.putText(img, "CLEAR", (49, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "BLUE", (175, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "GREEN", (285, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "RED", (415, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "YELLOW", (515, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


draw_buttons(paintWindow)

# =========================
# MediaPipe setup
# =========================
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mpDraw = mp.solutions.drawing_utils

# =========================
# Webcam
# =========================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    framergb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    draw_buttons(frame)

    result = hands.process(framergb)

    if result.multi_hand_landmarks:
        for handslms in result.multi_hand_landmarks:
            lm_list = []

            for lm in handslms.landmark:
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            mpDraw.draw_landmarks(frame, handslms, mpHands.HAND_CONNECTIONS)

            index_finger = lm_list[8]
            thumb = lm_list[4]

            cv2.circle(frame, index_finger, 8, (0, 255, 0), -1)

            # Distance between thumb & index finger
            dist = math.hypot(thumb[0] - index_finger[0],
                              thumb[1] - index_finger[1])

            # Pinch → stop drawing
            if dist < 40:
                bpoints.append(deque(maxlen=1024))
                gpoints.append(deque(maxlen=1024))
                rpoints.append(deque(maxlen=1024))
                ypoints.append(deque(maxlen=1024))

                blue_index += 1
                green_index += 1
                red_index += 1
                yellow_index += 1

            # Button selection
            elif index_finger[1] <= 65:
                if 40 <= index_finger[0] <= 140:
                    bpoints = [deque(maxlen=1024)]
                    gpoints = [deque(maxlen=1024)]
                    rpoints = [deque(maxlen=1024)]
                    ypoints = [deque(maxlen=1024)]
                    blue_index = green_index = red_index = yellow_index = 0
                    paintWindow[:, :, :] = 255

                elif 160 <= index_finger[0] <= 255:
                    colorIndex = 0
                elif 275 <= index_finger[0] <= 370:
                    colorIndex = 1
                elif 390 <= index_finger[0] <= 485:
                    colorIndex = 2
                elif 505 <= index_finger[0] <= 600:
                    colorIndex = 3

            # Drawing
            else:
                if colorIndex == 0:
                    bpoints[blue_index].appendleft(index_finger)
                elif colorIndex == 1:
                    gpoints[green_index].appendleft(index_finger)
                elif colorIndex == 2:
                    rpoints[red_index].appendleft(index_finger)
                elif colorIndex == 3:
                    ypoints[yellow_index].appendleft(index_finger)

    # =========================
    # Draw strokes
    # =========================
    all_points = [bpoints, gpoints, rpoints, ypoints]

    for i, color_points in enumerate(all_points):
        for stroke in color_points:
            for k in range(1, len(stroke)):
                cv2.line(frame, stroke[k - 1], stroke[k], colors[i], 2)
                cv2.line(paintWindow, stroke[k - 1], stroke[k], colors[i], 2)

    cv2.imshow("Output", frame)
    cv2.imshow("Paint", paintWindow)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
