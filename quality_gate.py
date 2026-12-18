"""
quality_gate.py - per-pulse SAFE-FAILURE rule used in Case 2.

Principle: a pulse is only reported as a measurement if every sample it was measured from is
trustworthy.  Otherwise it is returned with a status and reason - never silently dropped, never
silently repaired - and heart-rate is computed ONLY from adjacent valid pulses.

  VALID    all samples present, no frozen output, no discontinuity, clean enough (QC window Accept)
  REVIEW   information present but contaminated (noise / tone / wander): report only after a
           verified mitigation (see q1b_mitigation.py), never the raw number
  INVALID  information destroyed (gap, frozen output, step) inside the pulse's analysis span
"""
import numpy as np
import pandas as pd

import ppg_lib as L

PRE_S, POST_S = 0.30, 0.80            # analysis span: foot search window .. next foot


def pulse_gate(rec: L.Recording, fs: float = L.FS) -> pd.DataFrame:
    x = rec.x
    n = len(x)
    anchors = L.detect_beats(x, fs)
    qc = L.window_qc(rec, fs)
    # sample-level masks for "destroyed information"
    nan_m = np.isnan(x)
    flat_m = np.zeros(n, bool)
    for a, b in L.detect_flatlines(x, L.QC["flat_review_len"]):
        flat_m[a:b + 1] = True
    jump_m = np.zeros(n, bool)
    jumps, _ = L.detect_jumps(x, fs)
    W = int(L.QC["win_s"] * fs)
    for j in jumps:                      # only trust the raw jump test where noise does not dominate
        w = min(j // W, len(qc) - 1)
        if qc.snr_oob_db.iloc[w] >= L.QC["snr_hf_accept_db"]:
            jump_m[max(j - 1, 0):j + 3] = True
    rows = []
    for a in anchors:
        lo, hi = max(int(a - PRE_S * fs), 0), min(int(a + POST_S * fs), n)
        reasons = []
        if int(a + POST_S * fs) > n or int(a - PRE_S * fs) < 0:
            reasons.append("span runs past record edge")
        if nan_m[lo:hi].any():
            reasons.append("missing samples in span")
        if flat_m[lo:hi].any():
            reasons.append("frozen output in span")
        if jump_m[lo:hi].any():
            reasons.append("discontinuity in span")
        status = "INVALID" if reasons else "VALID"
        if status == "VALID":
            w0, w1 = lo // W, min((hi - 1) // W, len(qc) - 1)
            sub = qc.iloc[w0:w1 + 1]
            if (sub.morph == "Review").any():
                status = "REVIEW"
                reasons = sorted({r for t in sub.why_morph for r in t.split("; ") if r})
        rows.append(dict(anchor_s=a / fs, status=status, reason="; ".join(reasons)))
    return pd.DataFrame(rows)


def gated_heart_rate(gate: pd.DataFrame, accept=("VALID",)) -> dict:
    """Heart rate from inter-beat intervals between ADJACENT accepted pulses only.  An IBI that
    spans a rejected pulse or a data gap is never used (it would be ~2x too long or too short)."""
    ok = gate.status.isin(accept).values
    t = gate.anchor_s.values
    ibis = [t[i + 1] - t[i] for i in range(len(t) - 1) if ok[i] and ok[i + 1]]
    if not ibis:
        return dict(n_ibi=0, hr_bpm=np.nan)
    return dict(n_ibi=len(ibis), hr_bpm=60.0 / float(np.median(ibis)),
                ibi_sd_ms=1000 * float(np.std(ibis)))
