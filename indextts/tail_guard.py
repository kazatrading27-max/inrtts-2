"""Code-level tail guard: stop at the first long silence run (pre-vocoder).

Why this exists (measured 2026-11-29 on the live API with real Amharic lines):
after finishing a line the model does not always emit EOS. It can emit 2-6 s of
silence codes and then RESUME for 5-9 s, which the vocoder renders as bursts or
breathy noise after the speech. Trimming that in the audio domain cannot work:
14 of 25 long residuals are broadband junk while 9 are legitimate tonal decays
that must be kept, and they overlap in every frame-level feature.

In the code domain the separation is unambiguous: silence is token 52. Cutting
the stream at the first long run prevents the junk from ever being synthesised.

Disabled by default; enable with INDEXTTS_STOP_ON_SILENCE_TOKENS (see infer_v2).
"""
from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence

SILENT_TOKEN = 52     # remove_long_silence()'s silent_token (config: mel codes)
STOP_TOKEN = 8193     # stop_mel_token
CODE_SECONDS = 0.020  # 1 code = 20 ms (code_lens * 1.72 frames @ 22.05 kHz/256 hop)


def stop_at_long_silence(codes: torch.Tensor, max_run: int = 100, keep_run: int = 10,
                         silent_token: int = SILENT_TOKEN,
                         stop_token: int = STOP_TOKEN,
                         stats: dict | None = None,
                         max_repeat: int = 0) -> tuple[torch.Tensor, int]:
    """Truncate every row at the first long run of silence (and/or repeated code).

    Args:
        codes: (b, s) integer tensor of mel codes (EOS may be present).
        max_run: minimum run of ``silent_token`` (52) to act on, in codes
            (100 = 2.0 s). <= 0 disables this rule.
        keep_run: silence codes kept after the cut so the ending still decays.
        silent_token / stop_token: code ids from the checkpoint config.
        stats: optional dict filled with ``rows_cut``, ``max_run`` (longest 52-run)
            and ``max_repeat`` (longest run of ANY single code). This is what makes
            a no-op diagnosable: "no long 52-run here" is a different defect from
            "the guard did not load".
        max_repeat: minimum run of any identical code to act on (<=0 disables).
            A codec's silence is not guaranteed to be token 52, so this catches a
            stuck/silence-like code whatever its id; 100 = 2.0 s.

    Returns:
        ``(codes, n_rows_cut)``. When nothing qualifies the *same* tensor object is
        returned, so a disabled or no-op call cannot alter generation.

    A run is only considered when at least one code precedes it: a leading pause
    can therefore never delete the whole utterance.
    """
    if stats is not None:
        stats.setdefault("rows_cut", 0)
        stats.setdefault("max_run", 0)
        stats.setdefault("max_repeat", 0)
    if not isinstance(codes, torch.Tensor) or codes.numel() == 0 or (max_run <= 0 and max_repeat <= 0):
        return codes, 0

    rows: list[torch.Tensor] = []
    cut_rows = 0
    longest_sil = 0
    longest_rep = 0
    for r in range(codes.shape[0]):
        row = codes[r]
        stop_idx = (row == stop_token).nonzero(as_tuple=False)
        end = int(stop_idx[0]) if stop_idx.numel() else int(row.numel())
        vals = row[:end].tolist()

        cut_sil = cut_rep = end
        run_sil = run_rep = 0
        decided_sil = decided_rep = False
        prev = None
        for i, v in enumerate(vals):
            if v == silent_token:
                run_sil += 1
                longest_sil = max(longest_sil, run_sil)
                if max_run > 0 and not decided_sil and run_sil >= max_run and i - run_sil + 1 > 0:
                    cut_sil = min(i + 1, i - run_sil + 1 + keep_run)
                    decided_sil = True
            else:
                run_sil = 0

            if v == prev:
                run_rep += 1
            else:
                run_rep = 1
                prev = v
            longest_rep = max(longest_rep, run_rep)
            if max_repeat > 0 and not decided_rep and run_rep >= max_repeat and i - run_rep + 1 > 0:
                cut_rep = min(i + 1, i - run_rep + 1 + keep_run)
                decided_rep = True

        cut = min(cut_sil, cut_rep)
        if cut < end:
            cut_rows += 1
        rows.append(row[:cut])

    if stats is not None:
        stats["max_run"] = max(stats.get("max_run", 0), longest_sil)
        stats["max_repeat"] = max(stats.get("max_repeat", 0), longest_rep)
        stats["rows_cut"] = stats.get("rows_cut", 0) + cut_rows

    if cut_rows == 0:
        return codes, 0
    out = pad_sequence(rows, batch_first=True, padding_value=stop_token)
    return out.to(codes.device), cut_rows
