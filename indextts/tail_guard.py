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
                         stats: dict | None = None) -> tuple[torch.Tensor, int]:
    """Truncate every row at the first run of >= ``max_run`` silence codes.

    Args:
        codes: (b, s) integer tensor of mel codes (EOS may be present).
        max_run: minimum run length to act on, in codes (100 = 2.0 s). <= 0 disables.
        keep_run: silence codes kept after the cut so the ending still decays.
        silent_token / stop_token: code ids from the checkpoint config.
        stats: optional dict filled with ``{"rows_cut": int, "max_run": int}`` so a
            caller can log WHY nothing happened (no long run vs disabled).

    Returns:
        ``(codes, n_rows_cut)``. When nothing qualifies the *same* tensor object is
        returned, so a disabled or no-op call cannot alter generation.

    A run is only considered when at least one non-silent code precedes it: a
    leading pause can therefore never delete the whole utterance.
    """
    if stats is not None:
        stats.setdefault("rows_cut", 0)
        stats.setdefault("max_run", 0)
    if max_run <= 0 or not isinstance(codes, torch.Tensor) or codes.numel() == 0:
        return codes, 0

    rows: list[torch.Tensor] = []
    cut_rows = 0
    longest = 0
    for r in range(codes.shape[0]):
        row = codes[r]
        stop_idx = (row == stop_token).nonzero(as_tuple=False)
        end = int(stop_idx[0]) if stop_idx.numel() else int(row.numel())
        quiet = (row[:end] == silent_token).tolist()

        cut, run, seen_content, decided = end, 0, False, False
        for i, is_silent in enumerate(quiet):
            if is_silent:
                run += 1
                longest = max(longest, run)
                if not decided and run >= max_run and seen_content:
                    # keep_run silence codes for a natural decay, never past the run
                    cut = min(i + 1, max(0, i - run + 1 + keep_run))
                    decided = True          # keep counting this run for the stats
            else:
                run = 0
                seen_content = True

        if cut < end:
            cut_rows += 1
        rows.append(row[:cut])

    if stats is not None:
        stats["max_run"] = max(stats.get("max_run", 0), longest)
        stats["rows_cut"] = stats.get("rows_cut", 0) + cut_rows

    if cut_rows == 0:
        return codes, 0
    out = pad_sequence(rows, batch_first=True, padding_value=stop_token)
    return out.to(codes.device), cut_rows
