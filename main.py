
import cv2
import mediapipe as mp
import time

# =====================================
# 1. OPEN WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not detected!")
    exit()

# =====================================
# 2. INITIALIZE MEDIAPIPE
# =====================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# =====================================
# 3. FINGER COUNTING FUNCTION
# =====================================


import math

def count_fingers(landmarks, hand_label):

    count = 0

    # Calculate hand size using wrist and middle finger base
    wrist = landmarks[0]
    middle_base = landmarks[9]

    hand_size = math.hypot(
        middle_base.x - wrist.x,
        middle_base.y - wrist.y
    )

    # -----------------------------
    # THUMB DETECTION
    # -----------------------------

    thumb_tip = landmarks[4]
    index_base = landmarks[5]

    thumb_distance = math.hypot(
        thumb_tip.x - index_base.x,
        thumb_tip.y - index_base.y
    )

    # Thumb is open when sufficiently away
    # from the base of the index finger
    if thumb_distance > hand_size * 0.45:
        count += 1

    # -----------------------------
    # OTHER FOUR FINGERS
    # -----------------------------

    finger_tips = [8, 12, 16, 20]
    finger_joints = [6, 10, 14, 18]

    for tip, joint in zip(finger_tips, finger_joints):

        if landmarks[tip].y < landmarks[joint].y:
            count += 1

    return count


# =====================================
# 4. START HAND DETECTION
# =====================================

try:

    with HandLandmarker.create_from_options(options) as landmarker:

        print("Finger counting started!")
        print("Press Q to exit.")

        while True:

            success, frame = cap.read()

            if not success:
                print("Unable to read webcam!")
                break

            # Mirror camera
            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Create MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Detect hands
            timestamp_ms = int(time.monotonic() * 1000)

            results = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            total_fingers = 0

            right_count = 0
            left_count = 0

            # =====================================
            # 5. DISPLAY COUNTER BACKGROUND
            # =====================================

            cv2.rectangle(
                frame,
                (10, 10),
                (350, 170),
                (30, 30, 30),
                -1
            )

            # =====================================
            # 6. PROCESS DETECTED HANDS
            # =====================================

            if results.hand_landmarks:

                for index, hand_landmarks in enumerate(
                    results.hand_landmarks
                ):

                    # Get hand name
                    hand_label = results.handedness[index][0].category_name

                    # Count fingers
                    fingers = count_fingers(
                        hand_landmarks,
                        hand_label
                    )

                    total_fingers += fingers

                    if hand_label == "Right":
                        right_count = fingers
                    else:
                        left_count = fingers

                    # =====================================
                    # 7. DRAW HAND CONNECTIONS
                    # =====================================

                    for connection in connections:

                        start = hand_landmarks[connection.start]
                        end = hand_landmarks[connection.end]

                        x1 = int(start.x * width)
                        y1 = int(start.y * height)

                        x2 = int(end.x * width)
                        y2 = int(end.y * height)

                        cv2.line(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                    # =====================================
                    # 8. DRAW LANDMARK POINTS
                    # =====================================

                    for point in hand_landmarks:

                        x = int(point.x * width)
                        y = int(point.y * height)

                        cv2.circle(
                            frame,
                            (x, y),
                            5,
                            (0, 255, 0),
                            cv2.FILLED
                        )

                    # Display count near each hand
                    wrist = hand_landmarks[0]

                    label_x = int(wrist.x * width)
                    label_y = int(wrist.y * height) + 35

                    cv2.putText(
                        frame,
                        f"{hand_label}: {fingers}",
                        (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

            # =====================================
            # 9. DISPLAY FINAL COUNTS
            # =====================================

            cv2.putText(
                frame,
                f"RIGHT: {right_count}",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"LEFT: {left_count}",
                (25, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"TOTAL: {total_fingers}",
                (25, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2
            )

            # Show output
            cv2.imshow(
                "Real-Time Finger Counter",
                frame
            )

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:

    # Release webcam
    cap.release()
    cv2.destroyAllWindows()

    print("Finger Counter stopped!")
