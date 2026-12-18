"""
Case 2 - verification harness: "what test would verify the correction?"

We take the best-behaved stretch of S1 (first 29 s, before its own frozen tail) as a clean base,
inject KNOWN faults at KNOWN places, and measure whether the QC / safe-failure rules
  (a) detect the fault (recall),          (b) do not cry wolf on clean data (specificity),
  (c) trigger BEFORE the fault harms the measurement (the threshold is conservative enough),
  (d) keep the heart-rate honest (no interval is measured across a gap).

Run:  python case2_fault_injection.py       (about 1-2 minutes)

Harm definition: a pulse is "truly damaged" if any of peak time (>10 ms), height (>10 %),
area (>10 %), max slope (>10 %) is off vs the clean base, or cannot be measured.
FWHM is left out of the harm definition because it flips on 1-sample changes (see Q1B).
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ppg_lib as L
import quality_gate as G
from q1a_observe import impact_errors, TOL

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = os.path.join(HERE, "candidate_ppg_packets.json")
FS = L.FS
RNG = np.random.default_rng(7)
HARM_KEYS = ["t_peak_ms", "height_pct", "area_pct", "maxslope_pct"]


def setup():
    recs = L.load_recordings(DATA)
    base = recs["S1"].x[:5800].copy()
    anchors = L.detect_beats(base)
    f0 = L.beat_features(base, anchors)
    ok = (f0.t_peak_s.notna() & f0.area.notna()).values
    return base, anchors, f0, ok


def damaged_pulses(x, anchors, f0, ok):
    """Ground-truth: which reference-measurable pulses are really damaged in x."""
    e = impact_errors(L.beat_features(x, anchors), f0)[HARM_KEYS]
    tol = pd.Series({k: TOL[k] for k in HARM_KEYS})
    bad = (e.abs() > tol).any(axis=1) | e.isna().any(axis=1)
    return (bad.values & ok), e


def gate_flags(x, rid="inj"):
    rec = L.recording_from_array(rid, x)
    g = G.pulse_gate(rec)
    return rec, g


def match(anchors, gate):
    """status of the gate for each reference anchor (nearest detected pulse within 100 ms)."""
    st = []
    t = gate.anchor_s.values
    for a in anchors:
        j = np.argmin(np.abs(t - a / FS)) if len(t) else None
        st.append(gate.status.iloc[j] if j is not None and abs(t[j] - a / FS) < 0.1 else "NOT_DETECTED")
    return np.array(st)


# --------------------------------------------------------------------------- #
def t1_packet_loss(base, anchors, f0, ok, trials=20):
    rows = []
    for k in (1, 2, 3):                    # consecutive packets lost
        recall_gap = fa = miss_valid = 0
        naive_shift, hr_gate_err, hr_naive_err, hr_true = [], [], [], None
        hr_true = G.gated_heart_rate(G.pulse_gate(L.recording_from_array("clean", base)),
                                     ("VALID", "REVIEW"))["hr_bpm"]
        for _ in range(trials):
            s = int(RNG.integers(6, 50 - k))
            x = base.copy()
            x[s * 100:(s + k) * 100] = np.nan
            rec, g = gate_flags(x)
            found = rec.audit["missing_sequences"] == list(range(s, s + k))
            recall_gap += found
            dmg, _ = damaged_pulses(x, anchors, f0, ok)
            st = match(anchors, g)
            miss_valid += int(np.sum(dmg & (st == "VALID")))
            fa += int(np.sum(~dmg & ok & (st == "INVALID")))
            hr_g = G.gated_heart_rate(g, ("VALID", "REVIEW"))["hr_bpm"]
            # naive: close the gap and compute IBIs from the concatenated stream
            good = x[~np.isnan(x)]
            pk = L.detect_beats(good)
            hr_n = 60 / np.median(np.diff(pk) / FS) if len(pk) > 2 else np.nan
            ibi_all = np.diff(pk) / FS
            hr_gate_err.append(abs(hr_g - hr_true))
            hr_naive_err.append(abs(60 / np.mean(ibi_all) - hr_true))   # mean IBI, like a naive "beats/time"
            naive_shift.append(k * 100 / FS)
        rows.append(dict(packets_lost=k, gap_found_exactly_pct=100 * recall_gap / trials,
                         damaged_pulses_called_VALID=miss_valid, collateral_INVALID_per_trial=round(fa / trials, 2),
                         timing_shift_if_gap_ignored_s=naive_shift[0],
                         HR_err_gated_bpm_mean=round(float(np.mean(hr_gate_err)), 2),
                         HR_err_naive_concat_bpm_mean=round(float(np.mean(hr_naive_err)), 2)))
    return pd.DataFrame(rows)


def t2_frozen_output(base, anchors, f0, ok, trials=30):
    rows = []
    for mode in ("constant fill (0.72)", "hold last valid sample"):
        for L_ in (3, 5, 10, 20, 40):
            det = harm = harm_det = miss_valid = false_inv = 0
            for _ in range(trials):
                s = int(RNG.integers(300, 5400))
                x = base.copy()
                x[s:s + L_] = 0.72 if mode.startswith("constant") else x[s - 1]
                rec, g = gate_flags(x)
                flat = [r for r in L.detect_flatlines(x, 3) if r[0] <= s + L_ and r[1] >= s]
                det += bool([r for r in L.detect_flatlines(x, L.QC["flat_review_len"]) if r[0] <= s + L_ and r[1] >= s])
                dmg, _ = damaged_pulses(x, anchors, f0, ok)
                st = match(anchors, g)
                harm += int(dmg.any())
                miss_valid += int(np.sum(dmg & (st == "VALID")))
                false_inv += int(np.sum(~dmg & ok & (st == "INVALID")))
            rows.append(dict(fault=mode, length_samples=L_, length_ms=L_ * 5, flat_detector_recall_pct=round(100 * det / trials),
                             trials_with_real_damage_pct=round(100 * harm / trials),
                             damaged_pulses_called_VALID=miss_valid,
                             collateral_INVALID_pulses=false_inv))
    return pd.DataFrame(rows)


def t3_tones(base, anchors, f0, ok):
    rows = []
    n = np.arange(len(base))
    for f in (20.0, 60.0, 100.0):
        for amp in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
            ph = 0.3 if f < 100 else 0.0
            x = base + amp * np.cos(2 * np.pi * f * n / FS + ph)
            rec = L.recording_from_array("tone", x)
            q = L.window_qc(rec)
            dmg, e = damaged_pulses(x, anchors, f0, ok)
            rows.append(dict(tone_Hz=f, amplitude=amp, max_line_db=round(float(q.line_db.max()), 1),
                             QC_flags_Review=bool((q.morph != "Accept").any()),
                             pulses_truly_damaged=int(dmg.sum()),
                             raw_t_peak_err_ms_med=round(float(e.t_peak_ms.abs().median()), 2),
                             raw_maxslope_err_pct_med=round(float(e.maxslope_pct.abs().median()), 2)))
    return pd.DataFrame(rows)


def t4_noise(base, anchors, f0, ok):
    rows = []
    for sigma in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        w = RNG.normal(size=len(base))
        w = L.zp_filter(w, L.butter_sos("band", [25, 45], 4)) if False else w   # white; see note
        x = base + sigma * w
        rec = L.recording_from_array("noise", x)
        q = L.window_qc(rec)
        _, e_raw = damaged_pulses(x, anchors, f0, ok)
        y = L.zp_filter(x, L.butter_sos("low", 15, 4))
        _, e_f = damaged_pulses(y, anchors, f0, ok)
        rows.append(dict(white_noise_sigma=sigma, median_snr_oob_db=round(float(q.snr_oob_db.median()), 1),
                         QC_morph=q.morph.value_counts().idxmax(),
                         raw_t_peak_ms_med=round(float(e_raw.t_peak_ms.abs().median()), 2),
                         raw_height_pct_med=round(float(e_raw.height_pct.abs().median()), 2),
                         raw_maxslope_pct_med=round(float(e_raw.maxslope_pct.abs().median()), 1),
                         LP15_t_peak_ms_med=round(float(e_f.t_peak_ms.abs().median()), 2),
                         LP15_maxslope_pct_med=round(float(e_f.maxslope_pct.abs().median()), 2)))
    return pd.DataFrame(rows)


def t5_clean_controls(base, anchors, f0, ok):
    rows = []
    for name, x in (("clean S1[0:29 s]", base),
                    ("clean + 0.001 white noise", base + 0.001 * RNG.normal(size=len(base)))):
        rec, g = gate_flags(x)
        q = L.window_qc(rec)
        st = match(anchors, g)
        rows.append(dict(control=name, windows_not_accept=int((q.morph != "Accept").sum()),
                         measurable_pulses=int(ok.sum()),
                         pulses_VALID=int(np.sum((st == "VALID") & ok)),
                         pulses_REVIEW_or_INVALID=int(np.sum((st != "VALID") & ok))))
    return pd.DataFrame(rows)


def fig_summary(t2, t4):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for mode, g in t2.groupby("fault"):
        ax[0].plot(g.length_ms, g.flat_detector_recall_pct, "o-", label=f"detector recall: {mode}")
        ax[0].plot(g.length_ms, g.trials_with_real_damage_pct, "x--", label=f"real damage: {mode}")
    ax[0].axvline(L.QC["flat_review_len"] * 5, color="grey", ls=":")
    ax[0].set_xlabel("frozen length (ms)")
    ax[0].set_ylabel("% of trials")
    ax[0].set_title("Frozen-output detector vs harm")
    ax[0].legend(fontsize=7)
    ax[1].semilogy(t4.median_snr_oob_db, t4.raw_t_peak_ms_med, "o-", label="raw: peak-time error (ms)")
    ax[1].semilogy(t4.median_snr_oob_db, t4.raw_maxslope_pct_med, "s-", label="raw: max-slope error (%)")
    ax[1].semilogy(t4.median_snr_oob_db, t4.LP15_t_peak_ms_med.clip(lower=1e-2), "o--", label="after LP15: peak-time (ms)")
    ax[1].axvline(L.QC["snr_hf_accept_db"], color="g", ls=":", label="Accept threshold")
    ax[1].axvline(L.QC["snr_hf_review_db"], color="r", ls=":", label="strong-Review threshold")
    ax[1].invert_xaxis()
    ax[1].set_xlabel("out-of-band SNR of the window (dB), worse to the right")
    ax[1].set_title("Calibration: how much noise before timing is harmed?")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig12_fault_injection_summary.png"), dpi=130)
    plt.close(fig)


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    base, anchors, f0, ok = setup()
    print(f"Base: S1[0:29 s], {ok.sum()} measurable pulses.")
    out = {}
    print("\n[T1] Packet loss (random position, 20 trials each)")
    out["t1"] = t1_packet_loss(base, anchors, f0, ok)
    print(out["t1"].to_string(index=False))
    print("\n[T2] Frozen output (30 trials each)")
    out["t2"] = t2_frozen_output(base, anchors, f0, ok)
    print(out["t2"].to_string(index=False))
    print("\n[T3] Narrow-band tones")
    out["t3"] = t3_tones(base, anchors, f0, ok)
    print(out["t3"].to_string(index=False))
    print("\n[T4] White noise level vs measurement error (and what LP15 recovers)")
    out["t4"] = t4_noise(base, anchors, f0, ok)
    print(out["t4"].to_string(index=False))
    print("\n[T5] Negative controls (no fault injected)")
    out["t5"] = t5_clean_controls(base, anchors, f0, ok)
    print(out["t5"].to_string(index=False))
    for k, v in out.items():
        v.to_csv(os.path.join(OUT, f"case2_{k}.csv"), index=False)
    fig_summary(out["t2"], out["t4"])
    print("\nsaved outputs/fig12_fault_injection_summary.png and outputs/case2_t*.csv")
    return out


if __name__ == "__main__":
    main()
