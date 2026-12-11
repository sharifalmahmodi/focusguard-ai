# FocusGuard AI — Real-Time Attention Monitoring

A webcam system that classifies a user's attention state in real time —
**attentive**, **distracted** (head turned away), or **drowsy** (eyes
closed for a sustained period) — using facial landmarks, the Eye Aspect
Ratio, and a small frame-counting state machine that rejects normal blinks.

## How it works

```
webcam frame
  -> MediaPipe Face Mesh (468 facial landmarks)
  -> Eye Aspect Ratio (EAR) for both eyes + head-turn ratio
  -> state machine (sustained evidence, blink rejection)
  -> live overlay: state, EAR, turn ratio, blink count
```

**Eye Aspect Ratio** (Soukupova & Cech, 2016): for six eye landmarks
`p1..p6`, `EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)`. EAR stays around
0.30 while the eye is open and falls toward 0 on closure — independent
of face size and camera distance, which the unit tests verify.

**Head-turn proxy**: the nose tip's horizontal offset from the midpoint
between the eye centers, normalized by the inter-eye distance. Near 0
when facing the camera; beyond ±0.35 the head is clearly turned away.

**State machine** (`focusguard/ear.py`): a state change needs sustained
evidence counted in frames, so single-frame noise and normal blinks
(0.1–0.3 s) never trigger an alert:

| State | Rule (defaults, 30 fps) |
|---|---|
| Drowsy | EAR < 0.21 for 20 consecutive frames (~0.67 s) |
| Distracted | \|turn ratio\| > 0.35 for 15 consecutive frames (~0.5 s) |
| Attentive | otherwise |

Drowsiness takes priority over distraction. Short eye closures are
counted as blinks and shown in the overlay.

## Design choice: testable core, thin camera layer

All decision logic lives in `focusguard/ear.py` as pure geometry with
**zero camera/OpenCV/MediaPipe imports**, so it is unit-tested with
synthetic landmarks. `focusguard/monitor.py` is only the webcam +
MediaPipe + overlay shell around it.

## Run it

```bash
pip install -r requirements.txt
python -m focusguard.monitor   # press Q to quit
```

## Tests

```bash
python -m unittest discover -s tests -v   # 14 tests, no camera needed
```

Covered: open/closed eye EAR values, EAR scale invariance, head-turn
geometry, blink rejection, sustained-closure drowsiness, brief-glance
tolerance, drowsy-over-distracted priority, and recovery.

## Limitations (honest)

- Thresholds are sensible defaults, not calibrated per person; EAR
  baselines vary with eye shape and glasses.
- The head-turn measure is a 2D proxy, not a true 3D head pose; it
  detects sideways turns, not looking down at a phone.
- One face at a time; poor lighting degrades landmark quality.

## Tools

Python, OpenCV, MediaPipe Face Mesh.

---

*Rebuilt in December 2026 after the original repository was lost; the
core logic was rewritten and verified with the unit tests in this repo.*
