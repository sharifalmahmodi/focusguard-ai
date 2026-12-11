"""FocusGuard AI — real-time attention monitoring from a webcam.

Pipeline: webcam frame -> MediaPipe Face Mesh (468 landmarks)
-> EAR + head-turn ratio (focusguard.ear) -> attention state
-> session analytics (focusguard.session) -> live overlay and a
JSON report saved when you quit.

Examples:
    python -m focusguard.monitor
    python -m focusguard.monitor --calibrate 3      # 3 s personal EAR baseline
    python -m focusguard.monitor --camera 1 --report session.json
Press Q to quit.
"""

from __future__ import annotations

import argparse
import time

import cv2
import mediapipe as mp

from focusguard.ear import (
    AttentionMonitor,
    AttentionState,
    calibrate_ear_threshold,
    head_turn_ratio,
    mean_ear,
)
from focusguard.session import SessionTracker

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
    return [(landmarks[i].x * width, landmarks[i].y * height) for i in indices]


def _read_ear(face_mesh, cap):
    """Read one frame; return (frame, ear, turn) or (frame, None, None)."""
    ok, frame = cap.read()
    if not ok:
        return None, None, None
    frame = cv2.flip(frame, 1)  # mirror view, feels natural
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return frame, None, None
    lm = result.multi_face_landmarks[0].landmark
    left = _points(lm, LEFT_EYE, width, height)
    right = _points(lm, RIGHT_EYE, width, height)
    nose = (lm[NOSE_TIP].x * width, lm[NOSE_TIP].y * height)
    for eye in (left, right):
        for x, y in eye:
            cv2.circle(frame, (int(x), int(y)), 2, (255, 255, 0), -1)
    return frame, mean_ear(left, right), head_turn_ratio(left, right, nose)


def calibrate(face_mesh, cap, seconds: float) -> float:
    """Collect open-eye EAR samples while the user looks at the camera."""
    samples: list[float] = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        frame, ear, _ = _read_ear(face_mesh, cap)
        if frame is None:
            break
        if ear is not None:
            samples.append(ear)
        cv2.putText(
            frame, "CALIBRATING - look at the camera, eyes open",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
        )
        cv2.imshow("FocusGuard AI", frame)
        cv2.waitKey(1)
    threshold = calibrate_ear_threshold(samples)
    print(f"Calibration: {len(samples)} samples -> EAR threshold {threshold:.3f}")
    return threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="FocusGuard AI attention monitor")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument(
        "--calibrate", type=float, default=0.0, metavar="SECONDS",
        help="calibrate a personal EAR threshold for N seconds at startup",
    )
    parser.add_argument(
        "--ear-threshold", type=float, default=None,
        help="fixed EAR closure threshold (default 0.21, ignored with --calibrate)",
    )
    parser.add_argument(
        "--report", default="focusguard-session.json",
        help="where to save the JSON session report on quit",
    )
    args = parser.parse_args()

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam index {args.camera}.")

    monitor = AttentionMonitor()
    if args.ear_threshold is not None:
        monitor.ear_threshold = args.ear_threshold
    tracker = SessionTracker()

    try:
        if args.calibrate > 0:
            monitor.ear_threshold = calibrate(face_mesh, cap, args.calibrate)

        while True:
            frame, ear, turn = _read_ear(face_mesh, cap)
            if frame is None:
                break

            label, color = "NO FACE", (128, 128, 128)
            if ear is not None:
                state = monitor.update(ear, turn)
                tracker.record(state, time.monotonic())
                label, color = state.value.upper(), STATE_COLORS[state]
                cv2.putText(
                    frame,
                    f"EAR: {ear:.3f}  turn: {turn:+.2f}  "
                    f"blinks: {monitor.blink_count}  "
                    f"focus: {tracker.focus_score():.0f}%",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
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

    report = tracker.report(monitor.blink_count)
    tracker.save_report(args.report, monitor.blink_count)
    print(
        f"Session: {report['duration_seconds']:.0f}s, "
        f"focus score {report['focus_score_percent']}%, "
        f"distracted episodes {report['episodes']['distracted']}, "
        f"drowsy episodes {report['episodes']['drowsy']}, "
        f"blinks/min {report['blinks_per_minute']}"
    )
    print(f"Report saved to {args.report}")


if __name__ == "__main__":
    main()
