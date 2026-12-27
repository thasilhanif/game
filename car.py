import cv2
import mediapipe as mp
import numpy as np
import math

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Open the webcam feed
cap = None
try:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions and device index.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success or frame is None or frame.size == 0:
            print("Error: Could not read webcam frame.")
            break

        # Mirror the frame horizontally for a more natural webcam experience
        frame = cv2.flip(frame, 1)

        # Convert the BGR image to RGB
        h, w, c = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # Dictionary to keep track of hand positions
        hand_centers = {}

        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
            cv2.putText(frame, "BOTH HANDS DETECTED", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Extract positions for both hands
            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get handedness label (Left or Right)
                hand_label = results.multi_handedness[i].classification[0].label

                # Use the wrist or middle finger MCP as the center point anchor
                # Landmark 9 is the Middle Finger MCP joint
                cx = int(hand_landmarks.landmark[9].x * w)
                cy = int(hand_landmarks.landmark[9].y * h)
                hand_centers[hand_label] = (cx, cy)

                # Draw a colored circle on the tracking anchor point
                color = (255, 0, 0) if hand_label == "Left" else (0, 255, 0)
                cv2.circle(frame, (cx, cy), 12, color, cv2.FILLED)

            # Calculate steering metrics if both localized hands are parsed
            if "Left" in hand_centers and "Right" in hand_centers:
                left_hand = hand_centers["Left"]
                right_hand = hand_centers["Right"]

                # Draw the connection line representing the steering plane
                cv2.line(frame, left_hand, right_hand, (0, 215, 255), 3)

                # Calculate the angle of the slope between hands
                dx = right_hand[0] - left_hand[0]
                dy = right_hand[1] - left_hand[1]

                # Avoid divide-by-zero errors
                if dx == 0: dx = 0.00001

                # Calculate angle in degrees
                angle = math.degrees(math.atan2(-dy, dx))

                # Determine steering direction state based on structural thresholds
                if angle > 12:
                    direction = "TURN LEFT"
                    text_color = (0, 0, 255)
                elif angle < -12:
                    direction = "TURN RIGHT"
                    text_color = (0, 0, 255)
                else:
                    direction = "STRAIGHT"
                    text_color = (255, 255, 255)

                # Render UI telemetry data overlay onto image frame matrix
                cv2.putText(frame, direction, (w // 2 - 100, h - 60),
                            cv2.FONT_HERSHEY_DUPLEX, 1.2, text_color, 3)
                cv2.putText(frame, f"{angle:+.1f} deg", (w // 2 - 60, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
        else:
            cv2.putText(frame, "KEEP BOTH HANDS UP", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # Display the final composite frames rendering
        cv2.imshow('Virtual Steering Wheel', frame)

        # Break loop safely when pressing the 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    if cap is not None:
        cap.release()
    hands.close()
    cv2.destroyAllWindows()
