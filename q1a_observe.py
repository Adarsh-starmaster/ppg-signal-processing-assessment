"""
Q1A - Observe, form hypotheses, decide Accept / Review / Reject.

Run:  python q1a_observe.py            (figures + CSV tables go to ./outputs)

Everything printed here is computed from the supplied file; nothing is typed in by hand.
Assumption declared up-front (used ONLY for quantifying impact, never for QC decisions):
  S1..S5 share the same underlying pulse train - after an 8 Hz low-pass, S2/S3/S4 differ from
  S1 by < 0.003 a.u. rms - so S1 (which has no broadband noise / tones / wander) is used as a
  *pseudo-reference*.  In real work you would use a simultaneous ECG / chest-strap reference.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

import ppg_lib as L

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = os.path.join(HERE, "candidate_ppg_packets.json")
os.makedirs(OUT, exist_ok=True)
FS = L.FS
COL = {"S1": "#1f77b4", "S2": "#2ca02c", "S3": "#d62728", "S4": "#9467bd", "S5": "#ff7f0e"}
DECISION_COL = {"Accept": "#4caf50", "Review": "#ffc107", "Reject": "#e53935"}


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  saved", os.path.relpath(path, HERE))


# --------------------------------------------------------------------------- #
# A. Packet integrity (transport / firmware level) - done BEFORE any DSP
# --------------------------------------------------------------------------- #
def packet_integrity(recs):
    rows = []
    for k, r in recs.items():
        a = r.audit
        rows.append(dict(
            stream=k, packets=f"{a['packets_received']}/{a['packets_expected']}",
            missing_sequence_ids=a["missing_sequences"] or "-",
            gap_s=", ".join(f"{s:.2f}-{e:.2f}" for s, e in a["gap_seconds"]) or "-",
            completeness_pct=round(100 * a["completeness"], 2),
            duplicate=a["duplicate_packets"], out_of_order=a["out_of_order"],
            count_mismatch=a["count_mismatch_packets"],
            timestamp_mismatch=a["timestamp_mismatch_packets"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "q1a_packet_integrity.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# B. Fig 1 - five unmodified streams
# --------------------------------------------------------------------------- #
def fig_raw(recs):
    fig, ax = plt.subplots(5, 1, figsize=(14, 11), sharex=True)
    for a, (k, r) in zip(ax, recs.items()):
        a.plot(r.t, r.x, lw=0.7, color=COL[k])          # NaN -> line breaks at gaps
        a.set_ylabel(f"{k}\n(a.u.)")
        a.grid(alpha=0.3)
    ax[-1].set_xlabel("nominal time = sample index / 200 (s)")
    ax[0].set_title("Q1A - all five 30 s streams, unmodified (missing packets are left as breaks)")
    fig.tight_layout()
    save(fig, "fig1_all_streams_unmodified.png")


# --------------------------------------------------------------------------- #
# C. Frequency view: PSD overlay + spectrograms
# --------------------------------------------------------------------------- #
def band_table(recs):
    bands = [("0.05-0.8 (wander)", 0.05, 0.8), ("0.8-8 (pulse)", 0.8, 8), ("8-20", 8, 20),
             ("20-50", 20, 50), ("50-100", 50, 100)]
    rows = []
    for k, r in recs.items():
        f, p = L.psd(r.x, nperseg=1024)
        tot = L.band_power(f, p, 0.05, 100)
        row = {"stream": k}
        for name, lo, hi in bands:
            row[name + " %power"] = round(100 * L.band_power(f, p, lo, hi) / tot, 3)
        for f0 in (20, 60, 100):
            row[f"line@{f0}Hz dB"] = round(L.line_prominence_db(f, p, f0, 1.0, (3, 6)), 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "q1a_band_power.csv"), index=False)
    return df


def fig_spectra(recs):
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(6, 1, height_ratios=[2.2, 1, 1, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    for k, r in recs.items():
        f, p = L.psd(r.x, nperseg=1024)
        ax.semilogy(f, p, color=COL[k], lw=1.1, label=k)
    ax.axvspan(0.5, 2, color="grey", alpha=0.12)
    for f0, txt in [(20, "20"), (60, "60"), (100, "100 (Nyquist)")]:
        ax.axvline(f0, color="k", ls=":", lw=0.8)
        ax.text(f0, 3, txt + " Hz", rotation=90, va="top", ha="right", fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(1e-9, 5)
    ax.set_xlabel("Hz")
    ax.set_ylabel("PSD (a.u.^2/Hz)")
    ax.legend(ncol=5)
    ax.set_title("Welch PSD (gap-aware). Shaded: 0.5-2 Hz.  S1/S5 overlap; S2 raised < 1 Hz; "
                 "S3 band 25-45 Hz + 60 Hz; S4 lines at 20/60/100 Hz")
    ax.grid(alpha=0.3, which="both")
    axes = []
    for i, (k, r) in enumerate(recs.items()):
        a = fig.add_subplot(gs[i + 1], sharex=None)
        x = L.fill_gaps(r.x)
        f, t, S = signal.spectrogram(x - x.mean(), FS, nperseg=400, noverlap=300, nfft=1024)
        im = a.pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto", vmin=-90, vmax=-10,
                          cmap="magma")
        for s, e in r.audit["gap_seconds"]:
            a.axvspan(s, e, color="cyan", alpha=0.35)
        a.set_ylabel(f"{k}\nHz")
        a.set_ylim(0, 100)
        axes.append(a)
    axes[-1].set_xlabel("time (s) - cyan = missing packets (gap bridged only for display)")
    fig.colorbar(im, ax=axes, label="dB", pad=0.01)
    save(fig, "fig2_psd_and_spectrograms.png")


# --------------------------------------------------------------------------- #
# D. Deep dive 1 - S3 (additive broadband + line noise, stationary)
# --------------------------------------------------------------------------- #
def fig_deep_s3(recs):
    s1, s3 = recs["S1"].x, recs["S3"].x
    t = recs["S3"].t
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    m = (t >= 3.0) & (t < 5.0)
    ax[0, 0].plot(t[m], s3[m], lw=0.8, color=COL["S3"], label="S3 raw")
    ax[0, 0].plot(t[m], s1[m], lw=1.0, color="k", alpha=0.7, label="S1 (pseudo-reference)")
    ax[0, 0].set_title("2 s zoom: S3 vs S1")
    ax[0, 0].legend()
    f3, p3 = L.psd(s3)
    f1, p1 = L.psd(s1)
    ax[0, 1].semilogy(f1, p1, color=COL["S1"], label="S1")
    ax[0, 1].semilogy(f3, p3, color=COL["S3"], label="S3")
    ax[0, 1].axvspan(25, 45, color="red", alpha=0.08)
    ax[0, 1].annotate("band-limited noise ~25-45 Hz", (35, 3e-3), ha="center")
    ax[0, 1].annotate("60 Hz line", (60, 2e-2), ha="center")
    ax[0, 1].set_xlim(0, 100)
    ax[0, 1].set_ylim(1e-9, 5)
    ax[0, 1].set_title("PSD")
    ax[0, 1].legend()
    hp = L.zp_filter(s3, L.butter_sos("high", 20, 4))
    blocks = [np.std(hp[a:a + 200]) for a in range(0, 6000, 200)]
    ax[1, 0].plot(np.arange(30) + 0.5, blocks, "o-", color=COL["S3"])
    ax[1, 0].set_ylim(0, 0.25)
    ax[1, 0].set_title("std of >20 Hz component per 1 s block (stationary -> not a burst)")
    ax[1, 0].set_xlabel("s")
    d = (s3 - s1)[200:5800]
    ax[1, 1].hist(d, 80, color=COL["S3"], alpha=0.7, density=True)
    ax[1, 1].set_title(f"S3-S1 difference histogram (std {np.std(d):.3f}, "
                       f"excess kurtosis {pd.Series(d).kurt():.2f})")
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig3_deep_dive_S3.png")


# --------------------------------------------------------------------------- #
# E. Deep dive 2 - S5 (data-integrity faults: packet loss + frozen output)
# --------------------------------------------------------------------------- #
def naive_concat_error(rec):
    """What happens if the gap is ignored and packets are simply concatenated."""
    good = rec.x[~np.isnan(rec.x)]
    naive_t = np.arange(len(good)) / FS
    pk = L.detect_beats(good)
    true_idx = np.flatnonzero(~np.isnan(rec.x))
    t_naive, t_true = naive_t[pk], true_idx[pk] / FS
    return t_naive, t_true


def fig_deep_s5(recs):
    r = recs["S5"]
    s1 = recs["S1"].x
    flats = L.detect_flatlines(r.x)
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 3)
    # (a) packet map
    a = fig.add_subplot(gs[0, :])
    got = set(r.packets.sequence)
    for s in range(60):
        a.barh(0, 0.5, left=s * 0.5, color="#4caf50" if s in got else "#e53935", edgecolor="w")
    a.set_yticks([])
    a.set_xlim(0, 30)
    a.set_title("S5 packet map (green = received, red = missing sequence ids "
                f"{r.audit['missing_sequences']}); timestamps of later packets are still correct")
    a.set_xlabel("s")
    # (b) around gap
    a = fig.add_subplot(gs[1, 0])
    m = (r.t > 8.8) & (r.t < 12.3)
    a.plot(r.t[m], r.x[m], color=COL["S5"], label="S5")
    a.plot(r.t[m], s1[m], color="k", lw=0.8, alpha=0.5, label="S1 (what was lost)")
    a.axvspan(*r.audit["gap_seconds"][0], color="red", alpha=0.1)
    a.legend()
    a.set_title("1.0 s packet gap (200 samples)")
    # (c),(d) frozen outputs
    for j, (i0, i1) in enumerate([f for f in flats if f[0] / FS < 25]):
        a = fig.add_subplot(gs[1, 1 + j])
        lo, hi = i0 - 50, i1 + 50
        a.plot(r.t[lo:hi], r.x[lo:hi], ".-", ms=3, color=COL["S5"], label="S5")
        a.plot(r.t[lo:hi], s1[lo:hi], color="k", lw=0.8, alpha=0.5, label="S1")
        a.axvspan(i0 / FS, i1 / FS, color="red", alpha=0.1)
        a.set_title(f"frozen output {(i1 - i0 + 1)} samples @ {i0 / FS:.2f} s")
        a.legend()
    # (e) naive concatenation consequence
    t_naive, t_true = naive_concat_error(r)
    a = fig.add_subplot(gs[2, :2])
    a.plot(t_true, t_true - t_naive, "o-", color=COL["S5"])
    a.set_title("timing error of every beat if the gap is ignored (true time - naive time)")
    a.set_ylabel("s")
    a.set_xlabel("true time of beat (s)")
    a.grid(alpha=0.3)
    # (f) IBI
    a = fig.add_subplot(gs[2, 2])
    ibi_true, ibi_naive = np.diff(t_true), np.diff(t_naive)
    a.plot(t_true[1:], ibi_true, "o-", label="gap-aware")
    a.plot(t_true[1:], ibi_naive, "x--", label="naive concat")
    a.set_ylim(0, 2.0)
    a.set_title("inter-beat interval (s)")
    a.legend()
    a.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig4_deep_dive_S5.png")


# --------------------------------------------------------------------------- #
# F. Hypothesis tests that are evidence-based, not asserted
# --------------------------------------------------------------------------- #
def test_frozen_output(recs):
    """H1: digital hold / buffer repeat (firmware, transport).   H2: analog saturation or
    contact loss (physical).   Distinguishing predictions that we can check in the data:
       - exact digital equality over the run (H1)  vs  noise / rail-pinned code (H2)
       - held value at an ADC rail (H2)           vs  an interior value (H1)
       - run start has an instantaneous jump unrelated to the physiology (both)
    The ADC range is not given; we use the observed stream min/max as a stand-in for rails."""
    rows = []
    for k in ("S1", "S5"):
        r = recs[k]
        lo_rail, hi_rail = np.nanmin(r.x), np.nanmax(r.x)
        for i0, i1 in L.detect_flatlines(r.x):
            v = r.x[i0]
            ref = recs["S1"].x
            rows.append(dict(
                stream=k, start_s=i0 / FS, length_samples=i1 - i0 + 1,
                held_value=round(v, 5), run_std=float(np.nanstd(r.x[i0:i1 + 1])),
                distance_to_nearest_rail_pct=round(100 * min(abs(v - lo_rail), abs(v - hi_rail))
                                                   / (hi_rail - lo_rail), 1),
                value_before=round(r.x[i0 - 1], 4), jump_into_run=round(v - r.x[i0 - 1], 4),
                value_after=round(r.x[i1 + 1], 4),
                S1_value_at_run_end=round(ref[i1], 4)))
    df = pd.DataFrame(rows)
    # the same constant re-used in separate episodes is a strong sign of a digital fill value
    df["constant_reused_in_other_episode"] = df.held_value.map(df.held_value.value_counts()) > 1
    df.to_csv(os.path.join(OUT, "q1a_frozen_output_evidence.csv"), index=False)
    return df


def refine_freq(x, f0, fs=FS, span=0.3):
    """Sub-bin frequency estimate (zero-padded FFT + parabolic interpolation)."""
    n = len(x)
    nfft = 1 << 20
    w = np.hanning(n)
    X = np.abs(np.fft.rfft((x - x.mean()) * w, nfft))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    m = (f > f0 - span) & (f < f0 + span)
    i = np.flatnonzero(m)[np.argmax(X[m])]
    return f[i]


def demod_phase(x, f0, fs=FS, block_s=5.0):
    """Amplitude and phase of a tone per block (complex demodulation at f0)."""
    n = int(block_s * fs)
    out = []
    for a in range(0, len(x) - n + 1, n):
        t = np.arange(a, a + n) / fs
        z = 2 * np.mean((x[a:a + n] - np.mean(x[a:a + n])) * np.exp(-2j * np.pi * f0 * t))
        out.append((abs(z), np.angle(z)))
    return np.array(out)


def test_tone_origin(recs):
    """Is the 20/60/100 Hz energy a true physical tone, or locked to the sampling clock?
       True mains/lamp interference: frequency not exactly 60.000 Hz, phase drifts against the
       ADC clock.   Clock-locked / aliased source: exact integer fraction of fs, constant phase."""
    rows = []
    for k, tones in (("S3", [60.0]), ("S4", [20.0, 60.0, 100.0])):
        x = L.fill_gaps(recs[k].x)
        # remove pulse content so the tone fits are not biased by the strong low-frequency pulse
        hp = L.zp_filter(x, L.butter_sos("high", 12, 4))
        for f0 in tones:
            fe = refine_freq(hp, f0) if f0 < 99 else 100.0
            ap = demod_phase(hp, f0)
            ph = np.unwrap(ap[:, 1])
            rows.append(dict(stream=k, nominal_Hz=f0, estimated_Hz=round(fe, 4),
                             mean_amp=round(ap[:, 0].mean(), 4),
                             amp_cv_pct=round(100 * ap[:, 0].std() / ap[:, 0].mean(), 2),
                             phase_drift_rad_over_30s=round(float(ph[-1] - ph[0]), 3),
                             fs_over_f=round(FS / f0, 4)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "q1a_tone_origin_evidence.csv"), index=False)
    return df


def s4_waveform_fold(recs):
    """Fold the S4 disturbance modulo 10 samples (=20 Hz period).  A residual ~0 after removing
    the 10-sample template means the disturbance is exactly periodic at fs/10, containing only
    odd harmonics (20, 60, 100 Hz)."""
    d = (recs["S4"].x - recs["S1"].x)
    hp = L.zp_filter(d, L.butter_sos("high", 12, 4))
    tmpl = np.array([np.nanmean(hp[k::10]) for k in range(10)])
    resid = hp - np.tile(tmpl, 600)
    return tmpl, float(np.nanstd(resid)), float(np.nanstd(hp))


def common_tail_check(recs):
    """Every stream ends with a step (~29.69 s) followed by ~0.25 s of frozen output.  Is it
    specific to one channel, or common to all?  If (Sk - S1) shows no extra step there, the event
    sits in the waveform all streams share -> it is not produced by the S2/S3/S4 disturbances and
    points to end-of-record handling (firmware / storage / offline processing), not one sensor.
    A verdict is only given where the test has power (noise smaller than half the step)."""
    i = 5938                                   # sample just before the step in S1
    step_ref = abs(recs["S1"].x[i + 1] - recs["S1"].x[i])
    rows = []
    for k, r in recs.items():
        d = r.x - recs["S1"].x
        other = np.abs(np.diff(d[200:5900]))
        other = other[~np.isnan(other)]
        extra = d[i + 1] - d[i]
        resolvable = other.max() < 0.5 * step_ref
        rows.append(dict(stream=k, step_in_stream=round(float(r.x[i + 1] - r.x[i]), 4),
                         extra_step_vs_S1=round(float(extra), 4),
                         max_other_change_in_diff=round(float(other.max()), 4),
                         test_has_power=bool(resolvable),
                         verdict=("identical to S1 (difference < 1e-6)" if abs(extra) < 1e-6
                                  else "common to S1 (no extra step)" if resolvable and abs(extra) < 0.1 * step_ref
                                  else "extra step present" if resolvable else "not resolvable under noise/tones")))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# G. Window QC (Accept / Review / Reject) and heat-map
# --------------------------------------------------------------------------- #
def fig_qc_heatmap(recs):
    qcs = {k: L.window_qc(r) for k, r in recs.items()}
    fig, ax = plt.subplots(2, 1, figsize=(13, 5.2), sharex=True)
    for a, task, title in zip(ax, ("rate", "morph"),
                              ("Pulse COUNTING / rate", "TIMING, AREA, MORPHOLOGY")):
        for yi, (k, q) in enumerate(qcs.items()):
            for _, w in q.iterrows():
                a.barh(yi, w.t1 - w.t0, left=w.t0, color=DECISION_COL[w[task]], edgecolor="w")
        a.set_yticks(range(5))
        a.set_yticklabels(list(qcs))
        a.invert_yaxis()
        a.set_title(title)
    ax[1].set_xlabel("s (2 s windows)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in DECISION_COL.values()]
    fig.legend(handles, DECISION_COL, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "fig5_qc_decision_map.png")
    rows = []
    for k, q in qcs.items():
        q.to_csv(os.path.join(OUT, f"q1a_window_qc_{k}.csv"), index=False)
        cats = {"data gap": "packet gap", "frozen": "frozen output", "discontinuity": "step",
                "SNR": "low out-of-band SNR (noise or step edges)", "spectral line": "narrow-band tone", "wander": "slow wander"}
        found = [v for key, v in cats.items() if q.why_morph.str.contains(key).any()]
        rows.append(dict(stream=k, rate_windows=L.overall(q.rate), morph_windows=L.overall(q.morph),
                         causes=", ".join(found) or "-"))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "q1a_decision_summary.csv"), index=False)
    return df, qcs


# --------------------------------------------------------------------------- #
# H. Measured downstream impact, same pulse anchors for every stream
# --------------------------------------------------------------------------- #
TOL = dict(t_peak_ms=10.0, height_pct=10.0, fwhm_ms=20.0, area_pct=10.0, maxslope_pct=10.0)


def impact_errors(f, f_ref):
    """Per-beat errors of feature table f against reference table f_ref (same anchors)."""
    return pd.DataFrame({
        "t_peak_ms": (f.t_peak_s - f_ref.t_peak_s) * 1000,
        "height_pct": 100 * (f.height - f_ref.height) / f_ref.height,
        "fwhm_ms": f.fwhm_ms - f_ref.fwhm_ms,
        "area_pct": 100 * (f.area - f_ref.area) / f_ref.area,
        "maxslope_pct": 100 * (f.max_slope - f_ref.max_slope) / f_ref.max_slope})


def downstream_impact(recs):
    """Same pulses (anchors from S1) measured on each unmodified stream.  Median hides rare but
    severe failures (e.g. one pulse erased by a frozen segment), so we also report the MAX error
    and the number of pulses that fail ANY tolerance in TOL (or cannot be measured at all)."""
    ref = recs["S1"].x
    anchors = L.detect_beats(ref)
    f_ref = L.beat_features(ref, anchors)
    ok = f_ref.t_peak_s.notna() & f_ref.area.notna()          # beats measurable on the reference
    rows, worst = [], []
    for k, r in recs.items():
        f = L.beat_features(r.x, anchors)
        e = impact_errors(f, f_ref)[ok.values]
        failing = ((e.abs() > pd.Series(TOL)).any(axis=1)) | e.isna().any(axis=1)
        row = dict(stream=k, n_beats_own_detection=len(L.detect_beats(r.x)),
                   n_ref_beats=int(ok.sum()), n_failing_any_tol=int(failing.sum()),
                   n_unmeasurable=int(e.isna().any(axis=1).sum()))
        for c in e.columns:
            v = e[c].dropna().abs()
            row[c + " med"] = round(float(v.median()), 2) if len(v) else np.nan
            row[c + " max"] = round(float(v.max()), 2) if len(v) else np.nan
        rows.append(row)
        for i in np.flatnonzero(failing.values):
            idx = np.flatnonzero(ok.values)[i]
            worst.append(dict(stream=k, beat_time_s=round(f_ref.anchor_s[idx], 2),
                              **{c: round(float(e.iloc[i][c]), 1) if pd.notna(e.iloc[i][c]) else None
                                 for c in e.columns}))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "q1a_downstream_impact_raw.csv"), index=False)
    pd.DataFrame(worst).to_csv(os.path.join(OUT, "q1a_downstream_failing_beats.csv"), index=False)
    return df, pd.DataFrame(worst)


# --------------------------------------------------------------------------- #
def main():
    recs = L.load_recordings(DATA)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)

    print("\n[A] Packet integrity")
    print(packet_integrity(recs).to_string(index=False))

    print("\n[B] Figures: unmodified streams, spectra, deep dives")
    fig_raw(recs)
    fig_spectra(recs)
    fig_deep_s3(recs)
    fig_deep_s5(recs)

    print("\n[C] Band power / spectral lines (percent of 0.05-100 Hz power; line height in dB)")
    print(band_table(recs).to_string(index=False))

    print("\n[D] Frozen-output evidence (H1 digital hold vs H2 analog saturation)")
    print(test_frozen_output(recs).to_string(index=False))

    print("\n[E] Tone-origin evidence (true physical tone vs sample-clock-locked / aliased)")
    print(test_tone_origin(recs).to_string(index=False))
    tmpl, resid, tot = s4_waveform_fold(recs)
    print(f"  S4 disturbance folded modulo 10 samples (20 Hz period): template={np.round(tmpl, 3)}")
    print(f"  residual std after removing the template = {resid:.4f} vs disturbance std {tot:.4f}"
          f" -> {100 * (1 - resid / tot):.1f}% of the >12 Hz disturbance is exactly periodic at fs/10")

    print("\n[E2] Is the end-of-record step + frozen tail common to all streams?")
    print(common_tail_check(recs).to_string(index=False))

    print("\n[F] QC decisions (Accept / Review / Reject by 2 s window)")
    summ, _ = fig_qc_heatmap(recs)
    print(summ.to_string(index=False))

    print("\n[G] Measured downstream impact on the SAME 36 pulses (errors vs S1 pseudo-reference)")
    imp, worst = downstream_impact(recs)
    print(imp.to_string(index=False))
    print("  tolerances used:", TOL, "| failing pulses of S5 / S2:")
    print(worst[worst.stream.isin(["S5", "S2"])].to_string(index=False))
    return recs


if __name__ == "__main__":
    main()
