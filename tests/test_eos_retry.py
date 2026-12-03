"""Retry rule for the pause-then-resume tail defect.

Why this exists: eos_bias 3 fixes the runaway but can push a rare (text, seed)
pair into a different, wrong render (measured: one sad scene line became 8.74 s
at 89 Hz). So the bias is not a safe global default. This rule instead detects
the defect after generation and re-draws the line at the SAME bias with a fresh
seed — measured to recover both known runaways without ever invoking the bias.

Two properties matter and are tested here:
  1. the structural detector fires on pause-then-resume and NOT on normal
     delivery (including long lines and dramatic internal pauses);
  2. the detector is scored on RAW audio, because trim_audio_array compresses
     internal silence to 200 ms and would hide the gap it looks for.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_API = (Path(__file__).resolve().parents[1] / "api_server.py").read_text(encoding="utf-8")


def _load_helpers():
    """Extract the pure helpers without importing the model stack."""
    i = _API.index("def _pause_resume_score")
    j = _API.index("def _next_seed")
    ns = {"np": np, "_EOS_RETRY_MIN_GAP_S": 1.0,
          "_EOS_RETRY_MIN_TAIL_S": 1.0, "_EOS_RETRY_MIN_CHARS_PER_SEC": 3.0}
    exec(_API[i:j], ns)
    return ns


SR = 22050
HOP = 0.02


def _tone(seconds: float, amp: float = 0.3) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    return (amp * np.sin(2 * np.pi * 180 * t) * 32767).astype(np.int16)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.int16)


def test_continuous_speech_scores_zero():
    ns = _load_helpers()
    wav = np.concatenate([_tone(3.0)])
    assert ns["_pause_resume_score"](wav, SR) == 0.0


def test_short_pause_is_ignored():
    """Normal delivery pauses; only a long gap counts."""
    ns = _load_helpers()
    wav = np.concatenate([_tone(1.5), _silence(0.4), _tone(1.5)])
    assert ns["_pause_resume_score"](wav, SR) == 0.0


def test_runaway_after_a_long_gap_is_measured():
    """The defect: line ends, long silence, then speech resumes."""
    ns = _load_helpers()
    wav = np.concatenate([_tone(2.0), _silence(2.0), _tone(2.0)])
    score = ns["_pause_resume_score"](wav, SR)
    assert score == pytest.approx(2.0, abs=0.1), "must report the speech AFTER the gap"


def test_detector_flags_the_runaway_and_spares_normal_delivery():
    ns = _load_helpers()
    good = np.concatenate([_tone(1.5), _silence(0.4), _tone(1.5)])
    bad = np.concatenate([_tone(2.0), _silence(2.0), _tone(2.0)])
    text = "x" * 20
    assert not ns["_is_suspect_take"](good, SR, text)
    assert ns["_is_suspect_take"](bad, SR, text)


def test_absurd_length_is_a_backstop_even_without_a_gap():
    ns = _load_helpers()
    # continuous tone, but 40 chars over 30 s = 1.3 chars/s
    assert ns["_is_suspect_take"](_tone(30.0), SR, "x" * 40)


def test_measured_reference_values():
    """Regression anchors from the live server (2026-11-30, raw, bias 0).

    L04 runaway scored 1.60 s and L07 scored 1.12 s; all eight healthy lines
    scored exactly 0.00. If the detector's definition drifts, this fails.
    """
    ns = _load_helpers()
    # reconstruct the shapes: 4.2 s speech, gap, ~1.6 s of resumed speech
    l04_like = np.concatenate([_tone(4.2), _silence(2.3), _tone(1.6)])
    l07_like = np.concatenate([_tone(2.5), _silence(1.8), _tone(1.12)])
    assert ns["_is_suspect_take"](l04_like, SR, "ግዙፎቹ ስሜት የላቸውም ይላሉ።")
    assert ns["_is_suspect_take"](l07_like, SR, "ለሁለታችንም ግን ብዙም አልተሳካልንም።")


# --- wiring guards: the cheap way this silently stops working -----------------

def test_detection_happens_before_trimming():
    """trim_audio_array compresses internal silence to 200 ms."""
    i = _API.index("suspect = _EOS_RETRY_MIN_GAP_S > 0 and _is_suspect_take(")
    trim = _API.index("wav = trim_audio_array(raw0, sr)")
    assert i < trim, "detect on raw audio, then trim"


def test_baseline_score_is_the_raw_take_not_the_trimmed_one():
    """Regression: the retry once ran 3x and still returned the runaway.

    score0 was computed from the already-trimmed wav, which scores ~0.00, so no
    retry could ever be 'strictly cleaner' and the fix silently did nothing.
    Verified live (server 3af5ed): L04 took 56 s and still returned 6.46 s.
    """
    block = _API[_API.index("if suspect:"):][:900]
    assert "score0 = _raw_pause_resume(raw0, sr)" in block, \
        "the baseline must be scored from raw0"
    assert "_raw_pause_resume(wav," not in block, "never score the trimmed take"
    # and the comparison that decides whether to keep a retry
    assert "best_raw, best_score, best_rate = raw0, score0, rate0" in block


def test_retry_keeps_the_base_bias_and_only_changes_the_seed():
    block = _API[_API.index("if suspect:"):][:1800]
    assert 'retry_params["seed"]' in block
    assert 'retry_params["eos_bias"]' not in block, \
        "a seed retry needs no bias; raising it can corrupt some lines"


def test_retry_is_off_by_default():
    assert '"INDEXTTS_EOS_RETRY_MIN_GAP_S", "0"' in _API, "must be opt-in"


def test_retry_prefers_the_cleaner_take_never_a_worse_one():
    block = _API[_API.index("if suspect:"):][:1800]
    assert "if score2 < best_score:" in block, "only replace when strictly cleaner"
