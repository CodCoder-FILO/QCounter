from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from collections import deque
import time

model = YOLO("yolo26l.pt")
cap = cv2.VideoCapture("test.mp4")

queue_counts = []
timestamps = []
count_buffer = deque(maxlen=5)

# --- New tracking state ---
person_entry_times = {}
person_durations = {}

def get_video_time():
    return cap.get(cv2.CAP_PROP_POS_MSEC) / 1000

cv2.namedWindow("Queue Detector")
paused = False
frame = None

while cap.isOpened():
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = get_video_time()

        results = model.track(frame, classes=[0], conf=0.15, iou=0.45,
                              device="mps", persist=True, tracker="bytetrack.yaml")

        boxes = results[0].boxes
        active_ids = set()

        if boxes.id is not None:
            for track_id, box in zip(boxes.id.tolist(), boxes.xyxy.tolist()):
                track_id = int(track_id)
                active_ids.add(track_id)

                if track_id not in person_entry_times:
                    person_entry_times[track_id] = current_time

                duration = current_time - person_entry_times[track_id]
                person_durations[track_id] = duration

                x1, y1, x2, y2 = map(int, box)
                label = f"ID {track_id}: {duration:.1f}s"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        count_buffer.append(len(active_ids))
        stable_count = max(count_buffer)
        queue_counts.append(stable_count)
        timestamps.append(current_time)

        frame = results[0].plot()  #

    if frame is not None:
        cv2.imshow("Queue Detector", frame)

    key = cv2.waitKey(100) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        paused = not paused

cap.release()
cv2.destroyAllWindows()

# --- Summary ---
print("\n=== Queue Time Summary ===")
for track_id, duration in sorted(person_durations.items()):
    print(f"Person {track_id:>3}: {duration:.1f}s in queue")

if person_durations:
    avg = sum(person_durations.values()) / len(person_durations)
    print(f"\nAverage time in queue: {avg:.1f}s")
    print(f"Longest wait: {max(person_durations.values()):.1f}s")

# Plot queue length over time (unchanged)
plt.step(timestamps, queue_counts, where='post')
plt.xlabel("Time (s)")
plt.ylabel("People in queue")
plt.title("Queue length over time")
plt.show()