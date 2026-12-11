"""FocusGuard AI — real-time attention monitoring from a webcam.

Pipeline: webcam frame -> MediaPipe Face Mesh (468 landmarks)
-> EAR + head-turn ratio (focusguard.ear) -> attention state
-> on-screen overlay. Press Q to quit.

Run:  python -m focusguard.monitor
"""

from __future__ import annotations

import cv2
import mediapipe as mp

from focusguard.ear import AttentionMonitor, AttentionState, head_turn_ratio, mean_ear

# MediaPipe Face Mesh landmark indices.
# Six points per eye in EAR order (corner, lid, lid, corner, lid, lid).
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
NOSE_TIP = 1

STATE_COLORS = {  # BGR
    AttentionState.ATTENTIVE: (0, 200, 0),
    AttentionState.DISTRACTED: (0, 165, 255),
    AttentionState.DROWSY: (0, 0, 255),
}


def _points(landmarks, indices, width, height):
    return [
        (landmarks[i].x * width, landmarks[i].y * height) for i in indices
    ]


def main() -> None:
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    monitor = AttentionMonitor()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam (index 0).")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror view, feels natural
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            label, color = "NO FACE", (128, 128, 128)
            if result.multi_face_landmarks:
                lm = result.multi_face_landmarks[0].landmark
                left = _points(lm, LEFT_EYE, width, height)
                right = _points(lm, RIGHT_EYE, width, height)
                nose = (lm[NOSE_TIP].x * width, lm[NOSE_TIP].y * height)

                ear = mean_ear(left, right)
                turn = head_turn_ratio(left, right, nose)
                state = monitor.update(ear, turn)

                for eye in (left, right):
                    for x, y in eye:
                        cv2.circle(frame, (int(x), int(y)), 2, (255, 255, 0), -1)

                label = state.value.upper()
                color = STATE_COLORS[state]
                cv2.putText(
                    frame,
                    f"EAR: {ear:.3f}  turn: {turn:+.2f}  blinks: {monitor.blink_count}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            cv2.putText(
                frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2,
            )
            cv2.imshow("FocusGuard AI", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
