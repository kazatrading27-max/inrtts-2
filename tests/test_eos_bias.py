"""EOS logit bias: the model-level stop lever (default off).

Why this lever exists (measured 2026-11-30 on the live API): the tail defect is
not marked by silence code 52 (remove_long_silence already collapses those runs)
and not by any single repeated code, so a code-id rule cannot find the pause.
The remaining model-level control is the stop decision itself: bias the stop
token's logit so the model's own EOS wins earlier.

Per-request `eos_bias` (API field) or INDEXTTS_EOS_LOGIT_BIAS (env) sets it;
0 = previous behaviour.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import LogitsProcessor

# model_v2 pulls the whole GPT stack; load just the processor class from source
_SRC = (Path(__file__).resolve().parents[1] / "indextts" / "gpt" / "model_v2.py").read_text(encoding="utf-8")
_start = _SRC.index("class _EosBiasLogitsProcessor")
_end = _SRC.index("class GPT2InferenceModel")
_ns = {"LogitsProcessor": LogitsProcessor}
exec(_SRC[_start:_end], _ns)
_EosBiasLogitsProcessor = _ns["_EosBiasLogitsProcessor"]


def test_bias_only_touches_the_stop_column():
    scores = torch.zeros(2, 16)
    scores[:, 15] = -5.0
    out = _EosBiasLogitsProcessor(15, 2.5)(torch.zeros((2, 4), dtype=torch.long), scores)
    assert out[:, 15].tolist() == [-2.5, -2.5]
    assert out[:, :15].abs().sum().item() == 0.0, "other code logits must not move"


def test_bias_is_additive_per_step():
    p = _EosBiasLogitsProcessor(3, 1.0)
    s = torch.zeros(1, 8)
    s = p(None, s)
    s = p(None, s)
    assert s[0, 3].item() == 2.0


def test_zero_delta_is_a_no_op():
    scores = torch.randn(1, 8)
    out = _EosBiasLogitsProcessor(0, 0.0)(None, scores)
    assert torch.equal(out, scores)


def test_model_honours_env_default_and_per_request_override():
    """Source guards: the wiring is easy to lose in a refactor."""
    assert "INDEXTTS_EOS_LOGIT_BIAS" in _SRC
    i = _SRC.index('hf_generate_kwargs.pop("eos_bias"')
    block = _SRC[i:i + 600]
    assert "_EOS_LOGIT_BIAS" in block, "env default must be the fallback"
    assert "logits_processor.append(_EosBiasLogitsProcessor(" in block


def test_api_accepts_eos_bias_as_a_float():
    api = (Path(__file__).resolve().parents[1] / "api_server.py").read_text(encoding="utf-8")
    assert '"eos_bias"' in api[api.index("for key in (\"top_p\""):][:400], \
        "eos_bias must be forwarded from the request into infer()"
