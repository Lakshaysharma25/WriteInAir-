import cv2

cap = cv2.VideoCapture(0)  # 0 = default webcam

if not cap.isOpened():
    print("❌ Camera not found!")
else:
    print("✅ Camera found! Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Can't read frame")
        break

    cv2.imshow("Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()