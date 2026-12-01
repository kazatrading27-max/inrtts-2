"""Duration-targeted stop: give the AR loop a length hint (opt-in, default off).

Why this lever exists (paper + code, 2026-12-01):

The official IndexTTS2 paper trains the text-to-semantic module with a duration
target and randomly ZEROES that input 30% of the time, so both conditioned and
free-form generation are in-distribution. This fork disables the target:

    num_codes    = None   # never clamp GPT
    seg_use_speed = False # GPT forward always natural

and only rescales the vocoder afterwards. The autoregressive loop therefore
receives no length signal at all. Measured consequence: on some (text, seed)
pairs it keeps emitting codes after the last word -- the trailing tail.

This adds an OPT-IN duration hint estimated from the text at a characters-per-
second rate. Off by default (0), and the default path stays byte-identical.
"""
from pathlib import Path

import pytest

_INF = (Path(__file__).resolve().parents[1] / "indextts" / "infer_v2.py").read_text(encoding="utf-8")
_API = (Path(__file__).resolve().parents[1] / "api_server.py").read_text(encoding="utf-8")


def _estimate(text: str, cps: float) -> int:
    """Mirror of the inference-time formula (kept in sync by the source guard)."""
    return max(20, int(round(len(text) / cps * 50.0)))


def test_estimate_matches_measured_amharic_rate():
    """Sanity: the formula lands near the observed durations for real lines."""
    # L04 'ግዙፎቹ ስሜት የላቸውም ይላሉ።' = 19 chars, healthy take 2.79 s, runaway 6.46 s
    codes = _estimate("ግዙፎቹ ስሜት የላቸውም ይላሉ።", 7.6)
    assert 2.5 <= codes * 0.02 <= 3.2, f"{codes} codes = {codes*0.02:.2f}s"


def test_estimate_is_above_short_lines():
    """A 4-char line must still get a usable target, never below 20 codes."""
    assert _estimate("አዎ", 7.6) == 20


def test_default_is_off():
    assert '"INDEXTTS_DURATION_TARGET_CPS", "0"' in _INF, "must be opt-in"


def test_flag_disabled_keeps_the_old_path_verbatim():
    """num_codes stays None and seg_use_speed stays False when the rate is 0."""
    i = _INF.index("num_codes = None")
    block = _INF[i:i + 1400]
    assert "seg_use_speed = False" in block
    assert "if _dur_cps > 0:" in block, "the override must be gated by the rate"


def test_behavioural_simulation_of_the_gate():
    """The gate itself, executed: 0 must not touch num_codes/seg_use_speed."""
    def run(cps_req, env_cps, chars):
        num_codes, seg_use_speed = None, False
        _dur_cps = cps_req if cps_req > 0 else env_cps
        if _dur_cps > 0 and chars >= 4:
            num_codes = max(20, int(round(chars / _dur_cps * 50.0)))
            seg_use_speed = True
        return num_codes, seg_use_speed

    assert run(0.0, 0.0, 19) == (None, False), "default path must be untouched"
    codes, use = run(0.0, 7.6, 19)
    assert (codes, use) == (125, True)
    assert run(5.0, 7.6, 19)[0] == 190, "per-request value beats the env default"
    assert run(5.0, 7.6, 2) == (None, False), "too short to estimate"


def test_request_field_is_forwarded_by_the_api():
    assert '"duration_target_cps"' in _API[_API.index('for key in ("top_p"'):][:400]
    assert '"duration_target_cps", 0' in _INF, "infer() must pop it from generation_kwargs"


def test_conditional_path_needs_a_positive_target():
    """inference_speech asserts num_codes > 0 when use_speed; never pass None."""
    i = _INF.index("num_codes = max(20,")
    block = _INF[i:i + 600]
    assert "seg_use_speed = True" in block
    assert "torch.tensor([num_codes]" in block,         "emb() rejects a python int; the target must be a LongTensor"
