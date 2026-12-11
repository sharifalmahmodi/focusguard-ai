"""Session analytics for FocusGuard AI.

Turns the frame-by-frame state stream into a measurable session report:
time in each state, focus score, blink rate, and distraction/drowsy
episode counts. Pure logic, injected clock -> fully unit-testable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from focusguard.ear import AttentionState


@dataclass
class SessionTracker:
    """Accumulates attention states over time.

    Call `record(state, now)` once per frame with a monotonic timestamp
    in seconds. Durations are attributed to the state that was active
    during each interval.
    """

    _durations: dict[AttentionState, float] = field(
        default_factory=lambda: {s: 0.0 for s in AttentionState}
    )
    _episodes: dict[AttentionState, int] = field(
        default_factory=lambda: {s: 0 for s in AttentionState}
    )
    _last_state: AttentionState | None = None
    _last_time: float | None = None
    _start_time: float | None = None

    def record(self, state: AttentionState, now: float) -> None:
        if self._last_time is None:
            self._start_time = now
            self._episodes[state] += 1
        else:
            elapsed = max(0.0, now - self._last_time)
            self._durations[self._last_state] += elapsed
            if state is not self._last_state:
                self._episodes[state] += 1
        self._last_state = state
        self._last_time = now

    @property
    def total_seconds(self) -> float:
        return sum(self._durations.values())

    def focus_score(self) -> float:
        """Percentage of session time spent ATTENTIVE (0-100)."""
        total = self.total_seconds
        if total == 0:
            return 100.0
        return round(100.0 * self._durations[AttentionState.ATTENTIVE] / total, 1)

    def report(self, blink_count: int = 0) -> dict:
        total = self.total_seconds
        minutes = total / 60.0
        return {
            "duration_seconds": round(total, 1),
            "focus_score_percent": self.focus_score(),
            "time_in_state_seconds": {
                s.value: round(self._durations[s], 1) for s in AttentionState
            },
            "episodes": {s.value: self._episodes[s] for s in AttentionState},
            "blink_count": blink_count,
            "blinks_per_minute": round(blink_count / minutes, 1) if minutes else 0.0,
        }

    def save_report(self, path: str | Path, blink_count: int = 0) -> Path:
        path = Path(path)
        path.write_text(
            json.dumps(self.report(blink_count), indent=2), encoding="utf-8"
        )
        return path
