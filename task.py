import face_recognition
import cv2
import numpy as np
import csv
import os
import time
from datetime import datetime

# ---------------- CONFIG ---------------- #
DATASET_DIR = "registered_faces"
ATTENDANCE_DIR = "attendance"
COOLDOWN_SECONDS = 10   # Prevent rapid punch in/out flipping

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

# ---------------------------------------- #

# ---------------- CAMERA ---------------- #
video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("ERROR: Could not open webcam")
    exit()

# ---------------------------------------- #

known_face_encodings = []
known_face_names = []
attendance_status = {}
last_seen_time = {}

# -------- Load Registered Faces -------- #
def load_registered_faces():
    known_face_encodings.clear()
    known_face_names.clear()
    attendance_status.clear()
    last_seen_time.clear()

    for file in os.listdir(DATASET_DIR):
        path = os.path.join(DATASET_DIR, file)
        img = face_recognition.load_image_file(path)
        encodings = face_recognition.face_encodings(img)

        if encodings:
            name = os.path.splitext(file)[0]
            known_face_encodings.append(encodings[0])
            known_face_names.append(name)
            attendance_status[name] = "OUT"
            last_seen_time[name] = 0

    print(f"Loaded {len(known_face_names)} registered faces")

load_registered_faces()

# -------- Lighting Normalization -------- #
def normalize_lighting(frame):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y = cv2.equalizeHist(y)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)

# -------- Basic Liveness Check -------- #
def is_live(landmarks):
    if not landmarks:
        return False
    return "left_eye" in landmarks and "right_eye" in landmarks

# -------- Attendance File -------- #
today = datetime.now().strftime("%Y-%m-%d")
attendance_file = os.path.join(ATTENDANCE_DIR, f"{today}.csv")

if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Action", "Time"])

csv_file = open(attendance_file, "a", newline="")
writer = csv.writer(csv_file)

# -------- Log Function -------- #
def log_attendance(name, action):
    now = datetime.now().strftime("%H:%M:%S")
    writer.writerow([name, action, now])
    print(f"{name} - {action} at {now}")

# -------- Main Loop -------- #
print("System Started")
print("Press 'r' to register face | Press 'q' to quit")

while True:
    ret, frame = video_capture.read()

    if not ret:
        print("ERROR: Failed to grab frame")
        break

    frame = normalize_lighting(frame)

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = small_frame[:, :, ::-1]

    face_locations = face_recognition.face_locations(rgb_small, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_small, face_locations)
    face_landmarks = face_recognition.face_landmarks(rgb_small)

    for encoding, location, landmarks in zip(face_encodings, face_locations, face_landmarks):

        name = "Unknown"

        if known_face_encodings:
            matches = face_recognition.compare_faces(
                known_face_encodings, encoding, tolerance=0.45
            )
            distances = face_recognition.face_distance(
                known_face_encodings, encoding
            )

            best_match = np.argmin(distances)

            if matches[best_match] and is_live(landmarks):
                name = known_face_names[best_match]

                current_time = time.time()
                last_time = last_seen_time.get(name, 0)

                if current_time - last_time > COOLDOWN_SECONDS:
                    last_seen_time[name] = current_time

                    if attendance_status[name] == "OUT":
                        attendance_status[name] = "IN"
                        log_attendance(name, "PUNCH-IN")

                    else:
                        attendance_status[name] = "OUT"
                        log_attendance(name, "PUNCH-OUT")

        top, right, bottom, left = [v * 4 for v in location]

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(
            frame,
            name,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
        )

    cv2.imshow("Face Attendance System", frame)

    key = cv2.waitKey(1) & 0xFF

    # -------- Register Face -------- #
    if key == ord('r'):
        name = input("Enter user name: ").strip()

        if name:
            face_img = frame.copy()
            path = os.path.join(DATASET_DIR, f"{name}.jpg")
            cv2.imwrite(path, face_img)
            print(f"User '{name}' registered successfully.")
            load_registered_faces()
        else:
            print("Invalid name. Registration cancelled.")

    # -------- Exit -------- #
    if key == ord('q'):
        break

# -------- Cleanup -------- #
video_capture.release()
cv2.destroyAllWindows()
csv_file.close()

print("System Closed Cleanly")
