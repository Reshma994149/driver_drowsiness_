import cv2
import mediapipe as mp
import numpy as np
import time

mp_face_mesh = mp.solutions.face_mesh

# Eye landmark indexes (MediaPipe)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EYE_AR_THRESHOLD = 0.20
EYE_AR_CONSEC_FRAMES = 20

counter = 0

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    points = []
    for idx in eye_indices:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        points.append((x, y))

    # vertical distances
    A = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    B = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    # horizontal distance
    C = np.linalg.norm(np.array(points[0]) - np.array(points[3]))

    ear = (A + B) / (2.0 * C)
    return ear


def generate_frames():
    global counter

    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            success, frame = cap.read()
            if not success:
                break

            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            status = "No Face"

            if results.multi_face_landmarks:
                status = "Awake"

                face_landmarks = results.multi_face_landmarks[0].landmark

                leftEAR = eye_aspect_ratio(face_landmarks, LEFT_EYE, w, h)
                rightEAR = eye_aspect_ratio(face_landmarks, RIGHT_EYE, w, h)

                ear = (leftEAR + rightEAR) / 2.0

                if ear < EYE_AR_THRESHOLD:
                    counter += 1
                else:
                    counter = 0

                if counter >= EYE_AR_CONSEC_FRAMES:
                    status = "DROWSINESS ALERT!"

            cv2.putText(frame, status,
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255) if "ALERT" in status else (0, 255, 0),
                        3)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')