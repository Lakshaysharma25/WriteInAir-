import cv2
import mediapipe as mp
import urllib.request
import os

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )
    print("Downloaded!")

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                h, w, _ = frame.shape
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]

                # Draw connections - red glow effect
                for (a_idx, b_idx) in CONNECTIONS:
                    pt1, pt2 = points[a_idx], points[b_idx]
                    cv2.line(frame, pt1, pt2, (0, 0, 80), 8)    # dark shadow
                    cv2.line(frame, pt1, pt2, (0, 0, 255), 3)   # red line on top

                # Draw landmark dots
                for i, (cx, cy) in enumerate(points):
                    if i == 8:  # index fingertip - special
                        cv2.circle(frame, (cx, cy), 14, (255, 255, 255), -1)
                        cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)
                        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
                        cv2.putText(frame, f"({cx},{cy})", (cx+15, cy-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                    elif i in [4, 12, 16, 20]:  # other fingertips
                        cv2.circle(frame, (cx, cy), 8, (255, 255, 255), -1)
                        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                    else:
                        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)
                        cv2.circle(frame, (cx, cy), 3, (0, 0, 200), -1)

        # UI label
        cv2.putText(frame, "Air Writing - Hand Tracking", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, "Press Q to quit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

        cv2.imshow("Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()