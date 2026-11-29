"""Unit tests for indextts/tail_guard.py (code-level tail stop, default off).

The rule was derived from live measurements (2026-11-29): after finishing a line
the model can emit 2-6 s of silence codes and then resume with junk codes for
5-9 s. These tests pin the two properties that make it safe:

  * it never fires on a leading pause (that would delete the utterance)
  * it only ever shortens the stream, never reorders or invents codes
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indextts.tail_guard import stop_at_long_silence, SILENT_TOKEN, STOP_TOKEN


def codes(rows):
    return torch.tensor(rows, dtype=torch.int64)


def test_disabled_returns_the_same_object():
    c = codes([[100, 200, SILENT_TOKEN]])
    out, n = stop_at_long_silence(c, max_run=0)
    assert out is c and n == 0


def test_no_long_run_is_untouched():
    c = codes([[100, SILENT_TOKEN, SILENT_TOKEN, 200, STOP_TOKEN]])
    out, n = stop_at_long_silence(c, max_run=100)
    assert out is c and n == 0


def test_mid_stream_run_is_cut_at_its_start():
    body = [10, 11, 12] + [SILENT_TOKEN] * 120 + [20, 21, 22]
    c = codes([body + [STOP_TOKEN]])
    out, n = stop_at_long_silence(c, max_run=100, keep_run=10)
    assert n == 1
    row = out[0].tolist()
    assert row[:3] == [10, 11, 12], "content before the run must be kept"
    assert len(row) == 3 + 10, "keeps run start + keep_run silence codes"
    assert all(v == SILENT_TOKEN for v in row[3:])
    assert 20 not in row, "resumed junk must be gone"


def test_trailing_run_is_cut_but_keeps_a_decay():
    body = [10, 11] + [SILENT_TOKEN] * 100
    out, n = stop_at_long_silence(codes([body]), max_run=100, keep_run=10)
    assert n == 1 and len(out[0]) == 2 + 10


def test_leading_pause_never_fires():
    body = [SILENT_TOKEN] * 150 + [10, 11, 12]
    c = codes([body])
    out, n = stop_at_long_silence(c, max_run=100)
    assert out is c and n == 0, "a leading pause must not delete the utterance"


def test_run_below_threshold_is_ignored():
    body = [10] + [SILENT_TOKEN] * 40 + [11]
    c = codes([body])
    out, n = stop_at_long_silence(c, max_run=100)
    assert out is c and n == 0


def test_codes_after_eos_are_ignored():
    # a long silent run AFTER the stop token must not trigger a cut
    body = [10, 11, STOP_TOKEN] + [SILENT_TOKEN] * 200
    c = codes([body])
    out, n = stop_at_long_silence(c, max_run=100)
    assert out is c and n == 0


def test_batch_rows_cut_independently_and_padded_with_stop():
    a = [10, 11] + [SILENT_TOKEN] * 110 + [99]          # cut -> 2 + 10
    b = [20, 21, 22, 23, STOP_TOKEN] + [STOP_TOKEN] * 108   # untouched, same length
    c = codes([a, b])
    out, n = stop_at_long_silence(c, max_run=100, keep_run=10)
    assert n == 1 and out.shape == (2, 12)
    assert out[0].tolist() == [10, 11] + [SILENT_TOKEN] * 10
    assert out[1].tolist()[:5] == [20, 21, 22, 23, STOP_TOKEN]
    assert all(v == STOP_TOKEN for v in out[1][5:].tolist()), "padding must be STOP"


def test_keep_run_is_clamped_to_the_run():
    body = [10] + [SILENT_TOKEN] * 5 + [11, 12]         # run of 5
    out, n = stop_at_long_silence(codes([body]), max_run=5, keep_run=50)
    assert n == 1
    assert out[0].tolist() == [10] + [SILENT_TOKEN] * 5, "cannot keep past the run"


def test_empty_tensor_is_a_noop():
    c = torch.zeros((1, 0), dtype=torch.int64)
    out, n = stop_at_long_silence(c, max_run=100)
    assert out is c and n == 0


def test_guard_is_wired_before_remove_long_silence_and_env_gated():
    """remove_long_silence() collapses long silent runs to 10 codes, which would
    hide the very pattern the guard looks for - so the ordering matters."""
    src = (Path(__file__).resolve().parents[1] / "indextts" / "infer_v2.py").read_text(encoding="utf-8")
    i_guard = src.index("_n_cut = stop_at_long_silence(")
    i_rls = src.index("self.remove_long_silence(codes")
    assert i_guard < i_rls, "tail guard must run before remove_long_silence"
    gate = src[i_guard - 220:i_guard]
    assert "if _STOP_ON_SILENCE_TOKENS > 0 or _STOP_ON_REPEAT_TOKENS > 0:" in gate, "must stay env-gated"


def test_stats_explain_a_no_op():
    """Without this, "guard loaded but nothing matched" looks identical to
    "guard not loaded" - which is exactly what a silent server gives you."""
    st = {}
    body = [10] + [SILENT_TOKEN] * 40 + [11]
    out, n = stop_at_long_silence(codes([body]), max_run=100, stats=st)
    assert n == 0 and out is not None
    assert st["rows_cut"] == 0 and st["max_run"] == 40
    assert st["max_repeat"] >= 40, "the any-repeat stat must be reported too"


def test_stats_report_a_cut():
    st = {}
    body = [10, 11] + [SILENT_TOKEN] * 120 + [99]
    out, n = stop_at_long_silence(codes([body]), max_run=100, stats=st)
    assert n == 1 and st["rows_cut"] == 1 and st["max_run"] == 120


def test_repeat_mode_catches_a_stuck_code_that_is_not_52():
    """This codec's pause may not be token 52 at all - a long run of ANY single
    code is equally not speech, so it can be used as the stopping signal."""
    body = [10, 11] + [777] * 120 + [20]
    st = {}
    out, n = stop_at_long_silence(codes([body]), max_run=0, max_repeat=100, stats=st)
    assert n == 1
    assert out[0].tolist() == [10, 11] + [777] * 10
    assert st["max_repeat"] == 120


def test_both_rules_off_returns_the_same_object():
    c = codes([[1, 2, 3]])
    out, n = stop_at_long_silence(c, max_run=0, max_repeat=0)
    assert out is c and n == 0
