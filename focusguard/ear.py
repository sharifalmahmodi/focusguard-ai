"""Core attention logic for FocusGuard AI.

Pure geometry + a small state machine. No camera, OpenCV, or MediaPipe
imports here, so every rule can be unit-tested with synthetic landmarks.

Concepts
--------
Eye Aspect Ratio (EAR), from Soukupova & Cech (2016): for six eye
landmarks p1..p6 (corners p1/p4, lid pairs p2/p6 and p3/p5),

    EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)

EAR is roughly constant (~0.30) while the eye is open and falls toward
0 when the eye closes, independent of face size or camera distance.

Head-turn proxy: the nose tip's horizontal offset from the midpoint
between the two eye centers, normalized by the inter-eye distance.
Near 0 when facing the camera; grows as the head turns sideways.

States: ATTENTIVE, DISTRACTED (head turned away), DROWSY (eyes closed
for a sustained period — a normal blink is too short to trigger it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

Point = tuple[float, float]


class AttentionState(Enum):
    ATTENTIVE = "attentive"
    DISTRACTED = "distracted"
    DROWSY = "drowsy"


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(eye: list[Point]) -> float:
    """EAR for one eye given its 6 landmarks in order p1..p6."""
    if len(eye) != 6:
        raise ValueError(f"expected 6 eye landmarks, got {len(eye)}")
    vertical = _dist(eye[1], eye[5]) + _dist(eye[2], eye[4])
    horizontal = _dist(eye[0], eye[3])
    if horizontal == 0:
        return 0.0
    return vertical / (2.0 * horizontal)


def mean_ear(left_eye: list[Point], right_eye: list[Point]) -> float:
    return (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0


def _center(points: list[Point]) -> Point:
    return (
        sum(p[0] for p in points) / len(points),
        sum(p[1] for p in points) / len(points),
    )


def head_turn_ratio(
    left_eye: list[Point], right_eye: list[Point], nose_tip: Point
) -> float:
    """Signed nose offset from the eye midpoint, in inter-eye units.

    0.0 = facing the camera. |value| > ~0.35 = clearly turned away.
    """
    lc, rc = _center(left_eye), _center(right_eye)
    inter_eye = _dist(lc, rc)
    if inter_eye == 0:
        return 0.0
    midpoint_x = (lc[0] + rc[0]) / 2.0
    return (nose_tip[0] - midpoint_x) / inter_eye


def calibrate_ear_threshold(
    open_eye_samples: list[float], ratio: float = 0.75
) -> float:
    """Personal EAR threshold from a few seconds of open-eye samples.

    EAR baselines vary with eye shape and glasses, so a fixed 0.21
    misfires for some people. Calibration takes the median open-eye
    EAR and sets the closure threshold at `ratio` of it, clamped to a
    sane range so bad samples cannot produce an absurd threshold.
    """
    if not open_eye_samples:
        raise ValueError("calibration needs at least one sample")
    ordered = sorted(open_eye_samples)
    median = ordered[len(ordered) // 2]
    return min(0.28, max(0.15, median * ratio))


@dataclass
class AttentionMonitor:
    """Frame-by-frame state machine with blink rejection.

    A state change needs sustained evidence, counted in frames:
    - DROWSY: EAR below `ear_threshold` for `drowsy_frames` in a row.
      At 30 fps the default 20 frames = ~0.67 s; a normal blink
      (0.1-0.3 s) never triggers it.
    - DISTRACTED: |head_turn| above `turn_threshold` for
      `distracted_frames` in a row.
    - Otherwise ATTENTIVE. Drowsiness wins over distraction: closed
      eyes are the stronger signal.
    """

    ear_threshold: float = 0.21
    turn_threshold: float = 0.35
    drowsy_frames: int = 20
    distracted_frames: int = 15

    _closed_streak: int = field(default=0, init=False)
    _turned_streak: int = field(default=0, init=False)
    blink_count: int = field(default=0, init=False)
    state: AttentionState = field(default=AttentionState.ATTENTIVE, init=False)

    def update(self, ear: float, turn_ratio: float) -> AttentionState:
        if ear < self.ear_threshold:
            self._closed_streak += 1
        else:
            # A short closure that ends = one blink.
            if 0 < self._closed_streak < self.drowsy_frames:
                self.blink_count += 1
            self._closed_streak = 0

        if abs(turn_ratio) > self.turn_threshold:
            self._turned_streak += 1
        else:
            self._turned_streak = 0

        if self._closed_streak >= self.drowsy_frames:
            self.state = AttentionState.DROWSY
        elif self._turned_streak >= self.distracted_frames:
            self.state = AttentionState.DISTRACTED
        else:
            self.state = AttentionState.ATTENTIVE
        return self.state
