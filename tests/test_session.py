"""Unit tests for calibration and session analytics (no camera needed).

Run from the repo root:  python -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from focusguard.ear import AttentionState, calibrate_ear_threshold
from focusguard.session import SessionTracker


class TestCalibration(unittest.TestCase):
    def test_threshold_is_ratio_of_median(self):
        # median 0.32 * 0.75 = 0.24
        self.assertAlmostEqual(
            calibrate_ear_threshold([0.30, 0.32, 0.34]), 0.24
        )

    def test_threshold_clamped_high(self):
        self.assertEqual(calibrate_ear_threshold([0.60, 0.62]), 0.28)

    def test_threshold_clamped_low(self):
        self.assertEqual(calibrate_ear_threshold([0.10, 0.11]), 0.15)

    def test_empty_samples_raise(self):
        with self.assertRaises(ValueError):
            calibrate_ear_threshold([])


class TestSessionTracker(unittest.TestCase):
    def test_focus_score_is_attentive_share(self):
        t = SessionTracker()
        t.record(AttentionState.ATTENTIVE, 0.0)
        t.record(AttentionState.DISTRACTED, 30.0)   # 30 s attentive
        t.record(AttentionState.ATTENTIVE, 40.0)    # 10 s distracted
        t.record(AttentionState.ATTENTIVE, 60.0)    # 20 s attentive
        self.assertEqual(t.total_seconds, 60.0)
        self.assertAlmostEqual(t.focus_score(), 83.3)

    def test_episodes_count_transitions(self):
        t = SessionTracker()
        t.record(AttentionState.ATTENTIVE, 0.0)
        t.record(AttentionState.DROWSY, 10.0)
        t.record(AttentionState.ATTENTIVE, 15.0)
        t.record(AttentionState.DROWSY, 20.0)
        t.record(AttentionState.DROWSY, 25.0)
        report = t.report(blink_count=12)
        self.assertEqual(report["episodes"]["drowsy"], 2)
        self.assertEqual(report["episodes"]["attentive"], 2)
        self.assertEqual(report["time_in_state_seconds"]["drowsy"], 10.0)

    def test_blink_rate(self):
        t = SessionTracker()
        t.record(AttentionState.ATTENTIVE, 0.0)
        t.record(AttentionState.ATTENTIVE, 120.0)   # 2 minutes
        self.assertEqual(t.report(blink_count=30)["blinks_per_minute"], 15.0)

    def test_empty_session_is_safe(self):
        t = SessionTracker()
        self.assertEqual(t.focus_score(), 100.0)
        self.assertEqual(t.report()["duration_seconds"], 0.0)

    def test_report_saves_as_json(self):
        t = SessionTracker()
        t.record(AttentionState.ATTENTIVE, 0.0)
        t.record(AttentionState.ATTENTIVE, 60.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = t.save_report(Path(tmp) / "report.json", blink_count=15)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["focus_score_percent"], 100.0)
        self.assertEqual(data["blink_count"], 15)


if __name__ == "__main__":
    unittest.main()
