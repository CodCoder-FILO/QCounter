from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from collections import deque

model = YOLO("yolo26l.pt")
cap = cv2.VideoCapture("test.mp4")
queue_counts = []
timestamps = []
count_buffer = deque(maxlen=5)

cv2.namedWindow("Queue Detector")

def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"[{x}, {y}]")

cv2.setMouseCallback("Queue Detector", on_click)

paused = False
frame = None

while cap.isOpened():
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, classes=[0], conf=0.15, iou=0.45, device="mps")

        count_buffer.append(len(results[0].boxes))
        stable_count = max(count_buffer)

        queue_counts.append(stable_count)
        timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)

        frame = results[0].plot()

    if frame is not None:
        cv2.imshow("Queue Detector", frame)

    key = cv2.waitKey(100) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        paused = not paused

cap.release()
cv2.destroyAllWindows()

plt.step(timestamps, queue_counts, where='post')
plt.xlabel("Time (s)")
plt.ylabel("People in queue")
plt.title("Queue length over time")
plt.show()