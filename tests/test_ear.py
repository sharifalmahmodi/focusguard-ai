"""Unit tests for the pure attention logic (no camera needed).

Run from the repo root:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from focusguard.ear import (
    AttentionMonitor,
    AttentionState,
    eye_aspect_ratio,
    head_turn_ratio,
    mean_ear,
)


def open_eye(cx=0.0, cy=0.0, w=10.0, h=3.0):
    """Six landmarks of an open eye: width w, lid gap h -> EAR = h/w."""
    return [
        (cx - w / 2, cy),
        (cx - w / 6, cy - h / 2),
        (cx + w / 6, cy - h / 2),
        (cx + w / 2, cy),
        (cx + w / 6, cy + h / 2),
        (cx - w / 6, cy + h / 2),
    ]


def closed_eye(cx=0.0, cy=0.0):
    return open_eye(cx, cy, w=10.0, h=0.4)  # EAR = 0.04


class TestEar(unittest.TestCase):
    def test_open_eye_ear(self):
        self.assertAlmostEqual(eye_aspect_ratio(open_eye()), 0.30)

    def test_closed_eye_ear_near_zero(self):
        self.assertLess(eye_aspect_ratio(closed_eye()), 0.10)

    def test_ear_is_scale_invariant(self):
        small = eye_aspect_ratio(open_eye(w=10.0, h=3.0))
        big = eye_aspect_ratio(open_eye(w=40.0, h=12.0))
        self.assertAlmostEqual(small, big)

    def test_wrong_landmark_count_raises(self):
        with self.assertRaises(ValueError):
            eye_aspect_ratio([(0, 0)] * 5)

    def test_mean_ear_averages_both_eyes(self):
        self.assertAlmostEqual(
            mean_ear(open_eye(), closed_eye()), (0.30 + 0.04) / 2
        )


class TestHeadTurn(unittest.TestCase):
    def setUp(self):
        self.left = open_eye(cx=-20.0)
        self.right = open_eye(cx=20.0)

    def test_facing_camera_is_zero(self):
        self.assertAlmostEqual(
            head_turn_ratio(self.left, self.right, (0.0, 5.0)), 0.0
        )

    def test_turned_head_is_large(self):
        ratio = head_turn_ratio(self.left, self.right, (20.0, 5.0))
        self.assertGreater(abs(ratio), 0.35)


class TestMonitor(unittest.TestCase):
    def test_attentive_by_default(self):
        m = AttentionMonitor()
        self.assertEqual(m.update(0.30, 0.0), AttentionState.ATTENTIVE)

    def test_blink_is_not_drowsiness(self):
        m = AttentionMonitor(drowsy_frames=20)
        for _ in range(5):  # ~0.17 s at 30 fps: a normal blink
            state = m.update(0.05, 0.0)
        self.assertEqual(state, AttentionState.ATTENTIVE)
        m.update(0.30, 0.0)  # eyes open again
        self.assertEqual(m.blink_count, 1)

    def test_sustained_closure_is_drowsy(self):
        m = AttentionMonitor(drowsy_frames=20)
        for _ in range(19):
            state = m.update(0.05, 0.0)
        self.assertEqual(state, AttentionState.ATTENTIVE)
        self.assertEqual(m.update(0.05, 0.0), AttentionState.DROWSY)

    def test_sustained_turn_is_distracted(self):
        m = AttentionMonitor(distracted_frames=15)
        for _ in range(15):
            state = m.update(0.30, 0.60)
        self.assertEqual(state, AttentionState.DISTRACTED)

    def test_brief_glance_away_is_not_distracted(self):
        m = AttentionMonitor(distracted_frames=15)
        for _ in range(5):
            state = m.update(0.30, 0.60)
        self.assertEqual(state, AttentionState.ATTENTIVE)

    def test_drowsy_wins_over_distracted(self):
        m = AttentionMonitor(drowsy_frames=5, distracted_frames=5)
        for _ in range(5):
            state = m.update(0.05, 0.60)
        self.assertEqual(state, AttentionState.DROWSY)

    def test_recovers_when_eyes_reopen(self):
        m = AttentionMonitor(drowsy_frames=5)
        for _ in range(5):
            m.update(0.05, 0.0)
        self.assertEqual(m.update(0.30, 0.0), AttentionState.ATTENTIVE)


if __name__ == "__main__":
    unittest.main()
