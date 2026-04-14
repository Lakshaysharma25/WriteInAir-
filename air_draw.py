import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import os
from collections import deque

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)
]

COLORS = [
    ("Red",    (0, 0, 255)),
    ("Blue",   (255, 0, 0)),
    ("Green",  (0, 255, 0)),
    ("Yellow", (0, 255, 255)),
    ("Pink",   (180, 105, 255)),
    ("White",  (255, 255, 255)),
    ("Orange", (0, 165, 255)),
    ("Cyan",   (255, 255, 0)),
]

BRUSH_SIZES = [3, 5, 8, 12]
brush_idx = 1
current_color_idx = 0
current_color = COLORS[current_color_idx][1]

cap = cv2.VideoCapture(0)

# HD Quality settings
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
cap.set(cv2.CAP_PROP_BRIGHTNESS, 150)
cap.set(cv2.CAP_PROP_CONTRAST, 50)
cap.set(cv2.CAP_PROP_SHARPNESS, 125)

# Print actual resolution
actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
print(f"Running at: {int(actual_w)}x{int(actual_h)}")

ret, test_frame = cap.read()
H, W, _ = test_frame.shape
canvas = np.zeros((H, W, 3), dtype=np.uint8)

point_buffer = deque(maxlen=2)
prev_point = None

SWATCH_SIZE = 60
SWATCH_MARGIN = 10
PALETTE_TOP = 10
PALETTE_X = 10

def draw_palette(frame, current_idx):
    for i, (name, color) in enumerate(COLORS):
        x1 = PALETTE_X
        y1 = PALETTE_TOP + i * (SWATCH_SIZE + SWATCH_MARGIN)
        x2 = x1 + SWATCH_SIZE
        y2 = y1 + SWATCH_SIZE
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255,255,255), 1)
        if i == current_idx:
            cv2.rectangle(frame, (x1-4, y1-4), (x2+4, y2+4), (255,255,255), 3)
            cv2.putText(frame, name, (x2+6, y1+36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

def draw_brush_selector(frame, current_brush):
    by_start = PALETTE_TOP + len(COLORS) * (SWATCH_SIZE + SWATCH_MARGIN) + 20
    cv2.putText(frame, "Size:", (PALETTE_X, by_start),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    for i, size in enumerate(BRUSH_SIZES):
        cx = PALETTE_X + 12 + i * 22
        cy = by_start + 22
        thickness = -1 if i == current_brush else 1
        cv2.circle(frame, (cx, cy), size, (255,255,255), thickness)

def get_hovered_color(tx, ty):
    for i in range(len(COLORS)):
        x1 = PALETTE_X
        y1 = PALETTE_TOP + i * (SWATCH_SIZE + SWATCH_MARGIN)
        x2 = x1 + SWATCH_SIZE
        y2 = y1 + SWATCH_SIZE
        if x1 < tx < x2 and y1 < ty < y2:
            return i
    return None

def get_smoothed_point(buffer):
    if not buffer:
        return None
    return (int(np.mean([p[0] for p in buffer])),
            int(np.mean([p[1] for p in buffer])))

def fingers_up(hand):
    tips = [4, 8, 12, 16, 20]
    mids = [3, 6, 10, 14, 18]
    return [hand[tip].y < hand[mid].y for tip, mid in zip(tips, mids)]

def is_fist(hand):
    return all(hand[tip].y > hand[mid].y for tip, mid in zip([8,12,16,20],[6,10,14,18]))

def distance(p1, p2):
    return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def interpolate_points(p1, p2, max_gap=8):
    pts = []
    d = distance(p1, p2)
    if d == 0:
        return [p1]
    steps = max(1, int(d / max_gap))
    for i in range(steps + 1):
        t = i / steps
        x = int(p1[0] + t * (p2[0] - p1[0]))
        y = int(p1[1] + t * (p2[1] - p1[1]))
        pts.append((x, y))
    return pts

# Fullscreen window
cv2.namedWindow("Air Writing", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Air Writing", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        mode = "IDLE"

        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
                up = fingers_up(hand)

                for (a_idx, b_idx) in CONNECTIONS:
                    cv2.line(frame, points[a_idx], points[b_idx], (0,0,60), 7)
                    cv2.line(frame, points[a_idx], points[b_idx], current_color, 2)

                for i, (cx, cy) in enumerate(points):
                    if i == 8:
                        cv2.circle(frame, (cx, cy), 14, (255,255,255), -1)
                        cv2.circle(frame, (cx, cy), 10, current_color, -1)
                        cv2.circle(frame, (cx, cy), 4, (255,255,255), -1)
                    elif i in [4,12,16,20]:
                        cv2.circle(frame, (cx, cy), 7, (255,255,255), -1)
                        cv2.circle(frame, (cx, cy), 4, current_color, -1)
                    else:
                        cv2.circle(frame, (cx, cy), 4, (255,255,255), -1)
                        cv2.circle(frame, (cx, cy), 2, (40,40,40), -1)

                raw = points[8]
                point_buffer.append(raw)
                tip = get_smoothed_point(point_buffer)

                if is_fist(hand):
                    mode = "ERASER"
                    cv2.circle(canvas, tip, 40, (0,0,0), -1)
                    prev_point = None

                elif all(up):
                    mode = "COLOR PICK"
                    hovered = get_hovered_color(tip[0], tip[1])
                    if hovered is not None:
                        current_color_idx = hovered
                        current_color = COLORS[current_color_idx][1]
                    prev_point = None

                elif up[1] and not up[2] and not up[3] and not up[4]:
                    mode = "DRAWING"
                    brush_size = BRUSH_SIZES[brush_idx]
                    if prev_point:
                        dist = distance(prev_point, tip)
                        if dist < 200:
                            interp_pts = interpolate_points(prev_point, tip, max_gap=6)
                            for i in range(1, len(interp_pts)):
                                cv2.line(canvas, interp_pts[i-1], interp_pts[i],
                                         current_color, brush_size)
                        else:
                            cv2.circle(canvas, tip, brush_size, current_color, -1)
                    prev_point = tip

                elif up[1] and up[2]:
                    mode = "MOVE"
                    prev_point = None

                else:
                    prev_point = None

        else:
            prev_point = None
            point_buffer.clear()

        # Brighter background for HD clarity
        frame = cv2.addWeighted(frame, 0.85, np.zeros_like(frame), 0.15, 0)
        frame = cv2.addWeighted(frame, 1, canvas, 1, 0)

        draw_palette(frame, current_color_idx)
        draw_brush_selector(frame, brush_idx)

        mode_colors = {
            "DRAWING":    (0, 0, 255),
            "ERASER":     (0, 165, 255),
            "COLOR PICK": (0, 255, 255),
            "MOVE":       (200, 200, 200),
            "IDLE":       (100, 100, 100),
        }
        badge_color = mode_colors.get(mode, (255,255,255))
        cv2.rectangle(frame, (w-230, 10), (w-10, 60), (30,30,30), -1)
        cv2.rectangle(frame, (w-230, 10), (w-10, 60), badge_color, 2)
        cv2.putText(frame, mode, (w-220, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, badge_color, 2)

        instructions = [
            "1 finger  = Draw",
            "2 fingers = Move",
            "Fist      = Erase",
            "5 fingers = Pick color",
            "C = Clear | Q = Quit"
        ]
        for i, text in enumerate(instructions):
            cv2.putText(frame, text, (80, h - 140 + i*26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)

        cv2.imshow("Air Writing", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            canvas[:] = 0

cap.release()
cv2.destroyAllWindows()