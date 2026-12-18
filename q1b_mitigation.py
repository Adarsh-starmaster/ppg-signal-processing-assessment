"""
Q1B - choose, test and challenge ONE mitigation.

Recording chosen : S3  (pulses are clearly recognisable, but 25-50 Hz broadband noise and a
                        60 Hz line sit on top of them).
Method chosen    : zero-phase 4th-order Butterworth low-pass, fc = 15 Hz, applied segment-wise
                   (forward-backward => effective 8th-order magnitude, zero phase / zero delay).

Run:  python q1b_mitigation.py [S3|S4]      (default S3)

Structure
  1. Pre-registered expectations + failure criteria (written BEFORE the method is run)
  2. Run the method + competing alternatives
  3. Same pulse before/after, with measured descriptors
  4. All-pulse statistics, no exclusions (answers brief item Q4-B)
  5. Reference-free checks (spectrum, pulse-locked residual) - do not rely on S1
  6. Sensitivity to the cutoff and causal-vs-zero-phase comparison
  7. Verdict printed from the numbers, including what stays uncertain
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

import ppg_lib as L
from q1a_observe import impact_errors, TOL

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = os.path.join(HERE, "candidate_ppg_packets.json")
FS = L.FS
FC = 15.0

# ---------------------------------------------------------------------------
# 1. PRE-REGISTERED EXPECTATIONS (decided before looking at results)
# ---------------------------------------------------------------------------
PREREG = {
    "what_should_change": [
        "power above 20 Hz (the 25-50 Hz noise band and the 60 Hz line) falls by >= 40 dB",
        "raw descriptors that are inflated by noise (max upstroke slope, foot-to-peak height) "
        "move toward the reference; their error falls by >= 5x",
    ],
    "what_must_not_change": [
        "pulse timing: median |peak-time shift| vs reference <= 5 ms (zero phase, so ~0)",
        "in-band (0.05-8 Hz) power changes by < 0.1 dB  -> fundamentals/harmonics preserved",
        "area (DC gain 1) changes by < 3 %",
    ],
    "failure_criteria": [
        "max upstroke slope falls > 15 % BELOW the reference (over-smoothing the upstroke)",
        "peak height biased by > 3 % (systematic flattening of the systolic peak)",
        "a pulse-locked residual: raw-minus-filtered, averaged over beats, shows a deterministic "
        "pattern > 5 sigma of what pure noise would leave (filter is cutting signal, not noise)",
        "any previously measurable pulse becomes unmeasurable",
    ],
}


# ---------------------------------------------------------------------------
# 2. Methods
# ---------------------------------------------------------------------------
def make_methods(x: np.ndarray, rid: str = "S3") -> dict[str, np.ndarray]:
    m = {
        "raw": x,
        f"ZP-LP{FC:.0f} (chosen)": L.zp_filter(x, L.butter_sos("low", FC, 4)),
        "notch60 only": L.zp_filter(x, L.notch_sos(60.0, 30)),
        f"causal LP{FC:.0f}": L.causal_filter(x, L.butter_sos("low", FC, 4)),
        "SavGol 21/3": L.apply_segmentwise(x, lambda s: signal.savgol_filter(s, 21, 3)),
        "ZP-LP8": L.zp_filter(x, L.butter_sos("low", 8, 4)),
        "ZP-LP25": L.zp_filter(x, L.butter_sos("low", 25, 4)),
    }
    if rid == "S4":      # the 20 Hz tone sits just above fc: add a zero-phase notch in front
        m["notch20 + ZP-LP15"] = L.zp_filter(L.zp_filter(x, L.notch_sos(20.0, 20)),
                                             L.butter_sos("low", FC, 4))
    return m


def all_pulse_table(methods, ref, anchors):
    """Feature errors against the reference on EVERY pulse the reference can measure."""
    f_ref = L.beat_features(ref, anchors)
    ok = (f_ref.t_peak_s.notna() & f_ref.area.notna()).values
    rows, per_beat = [], {}
    for name, y in methods.items():
        f = L.beat_features(y, anchors)
        e = impact_errors(f, f_ref)[ok]
        per_beat[name] = (f, e)
        fail = ((e.abs() > pd.Series(TOL)).any(axis=1)) | e.isna().any(axis=1)
        row = dict(method=name, n_pulses=int(ok.sum()), n_unmeasurable=int(e.isna().any(axis=1).sum()),
                   n_fail_any_tol=int(fail.sum()))
        for c in e.columns:
            v = e[c].dropna()
            row[c + " med"] = round(float(v.abs().median()), 2)
            row[c + " max"] = round(float(v.abs().max()), 2)
            row[c + " bias"] = round(float(v.median()), 2)       # signed -> systematic error?
        # timing bias, signed (a smoothed asymmetric peak moves LATER even with zero phase delay)
        dt_peak = ((f.t_peak_s - f_ref.t_peak_s) * 1000)[ok]
        dt_slope = ((f.t_maxslope_s - f_ref.t_maxslope_s) * 1000)[ok]
        row["t_peak_ms SIGNED median"] = round(float(dt_peak.median()), 2)
        row["t_maxslope_ms SIGNED median"] = round(float(dt_slope.median()), 2)
        row["t_maxslope_ms med|err|"] = round(float(dt_slope.abs().median()), 2)
        rows.append(row)
    return pd.DataFrame(rows), per_beat, f_ref, ok


# ---------------------------------------------------------------------------
# 3. Same-pulse comparison
# ---------------------------------------------------------------------------
def pulse_card(x_raw, x_filt, ref, anchor):
    """Descriptors of ONE pulse computed on raw, filtered, and reference."""
    out = {}
    for nm, y in (("raw", x_raw), ("filtered", x_filt), ("reference S1", ref)):
        f = L.beat_features(y, np.array([anchor])).iloc[0]
        out[nm] = f
    cols = ["t_peak_s", "peak_val", "foot_val", "height", "rise_time_ms", "max_slope", "fwhm_ms",
            "area", "notch_depth"]
    return pd.DataFrame({k: v[cols] for k, v in out.items()}).T.round(4)


def fig_before_after(t, raw, filt, ref, anchor, card, fname):
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2)
    a = fig.add_subplot(gs[0, :])
    m = (t >= 3.0) & (t < 6.0)
    a.plot(t[m], raw[m], lw=0.7, color="#d62728", alpha=0.8, label="before (raw)")
    a.plot(t[m], filt[m], lw=1.6, color="#1f77b4", label=f"after (zero-phase LP {FC:.0f} Hz)")
    a.plot(t[m], ref[m], lw=1.0, color="k", ls="--", label="S1 pseudo-reference")
    a.axvspan(anchor / FS - 0.25, anchor / FS + 0.6, color="gold", alpha=0.18)
    a.set_title("Same 3 s interval before / after. Shaded = the single pulse analysed below")
    a.legend(loc="upper right")
    a.grid(alpha=0.3)
    # pulse zoom with markers
    a = fig.add_subplot(gs[1, 0])
    lo, hi = int(anchor - 0.30 * FS), int(anchor + 0.6 * FS)
    tt = t[lo:hi]
    a.plot(tt, raw[lo:hi], lw=0.8, color="#d62728", alpha=0.7, label="raw")
    a.plot(tt, filt[lo:hi], lw=1.8, color="#1f77b4", label="filtered")
    a.plot(tt, ref[lo:hi], lw=1.0, color="k", ls="--", label="reference")
    for nm, c, mk in (("raw", "#d62728", "v"), ("filtered", "#1f77b4", "o"), ("reference S1", "k", "s")):
        r = card.loc[nm]
        a.plot(r.t_peak_s, r.peak_val, mk, color=c, ms=8, mfc="none")
        h = r.foot_val + 0.5 * r.height
        # half-height line
        a.hlines(h, r.t_peak_s - r.fwhm_ms / 2000 - 0.02, r.t_peak_s + r.fwhm_ms / 2000, color=c,
                 lw=0.8, alpha=0.6)
    a.set_title("The same pulse: markers = peak (o/v/s), lines = half-height level")
    a.legend()
    a.grid(alpha=0.3)
    # spectra
    a = fig.add_subplot(gs[1, 1])
    for y, nm, c in ((raw, "before", "#d62728"), (filt, "after", "#1f77b4"), (ref, "S1", "k")):
        f, p = L.psd(y)
        a.semilogy(f, p, color=c, label=nm, lw=1.2)
    a.axvline(FC, color="grey", ls=":")
    a.text(FC + 0.5, 1e-1, f"fc={FC:.0f} Hz")
    a.set_ylim(1e-12, 5)
    a.set_xlim(0, 100)
    a.set_title("Spectrum before/after (below ~8 Hz the curves must coincide)")
    a.legend()
    a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_feature_errors(per_beat, names, fname):
    cols = ["t_peak_ms", "height_pct", "fwhm_ms", "area_pct", "maxslope_pct"]
    fig, ax = plt.subplots(1, 5, figsize=(16, 4.2))
    for a, c in zip(ax, cols):
        data = [per_beat[n][1][c].dropna().values for n in names]
        a.boxplot(data, showfliers=True, flierprops=dict(markersize=3))
        a.axhline(0, color="k", lw=0.6)
        a.axhspan(-TOL[c], TOL[c], color="green", alpha=0.08)
        a.set_xticklabels([n.split(" ")[0] for n in names], rotation=35, ha="right", fontsize=8)
        a.set_title(c + f"  (green = +/-{TOL[c]:g})")
        a.set_yscale("symlog", linthresh=10)
        a.grid(alpha=0.3)
    fig.suptitle("Per-pulse error vs reference, ALL pulses, no exclusions (symlog axis)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Reference-free checks
# ---------------------------------------------------------------------------
def reference_free_checks(raw, filt):
    f, pr = L.psd(raw, nperseg=2048)
    _, pf = L.psd(filt, nperseg=2048)
    inband = 10 * np.log10(L.band_power(f, pf, 0.05, 8) / L.band_power(f, pr, 0.05, 8))
    oob = 10 * np.log10(L.band_power(f, pf, 20, 100) / L.band_power(f, pr, 20, 100))
    line60 = 10 * np.log10(pf[(abs(f - 60) < 1)].max() / pr[(abs(f - 60) < 1)].max())
    return dict(inband_power_change_dB=round(float(inband), 3), oob_power_change_dB=round(float(oob), 1),
                line60_change_dB=round(float(line60), 1))


def pulse_locked_residual(raw, filt, anchors, ref=None, half=0.4):
    """Average (raw - filt) over all pulses aligned to the systolic anchor.  Pure noise averages
    to ~0 with sigma/sqrt(N); a deterministic leftover means the filter removed pulse shape.
    Returns the largest |mean residual| in units of the expected sigma/sqrt(N)."""
    n = int(half * FS)
    segs = np.array([(raw - filt)[a - n:a + n] for a in anchors if n < a < len(raw) - n
                     and not np.isnan((raw - filt)[a - n:a + n]).any()])
    mean = segs.mean(0)
    sigma = np.std(segs - mean, axis=0).mean()
    z = np.abs(mean) / (sigma / np.sqrt(len(segs)))
    out = dict(n_pulses=len(segs), noise_sigma=float(sigma), max_z=float(z.max()),
               max_mean_residual=float(np.abs(mean).max()))
    if ref is not None:           # true deterministic distortion = mean(filt - ref)
        d = np.array([(filt - ref)[a - n:a + n] for a in anchors if n < a < len(raw) - n
                      and not np.isnan((raw - filt)[a - n:a + n]).any()]).mean(0)
        out["max_mean_distortion_vs_ref"] = float(np.abs(d).max())
        out["mean_distortion_curve"] = d
    out["mean_residual_curve"] = mean
    return out, np.arange(-n, n) / FS


# ---------------------------------------------------------------------------
# 6. Sensitivity sweep
# ---------------------------------------------------------------------------
def cutoff_sweep(x, ref, anchors, fcs):
    f_ref = L.beat_features(ref, anchors)
    ok = (f_ref.t_peak_s.notna() & f_ref.area.notna()).values
    rows = []
    for fc in fcs:
        y = L.zp_filter(x, L.butter_sos("low", fc, 4))
        e = impact_errors(L.beat_features(y, anchors), f_ref)[ok]
        rows.append(dict(fc=fc, rmse_vs_ref=float(np.nanstd((y - ref)[200:5800])),
                         t_peak_rms_ms=float(np.sqrt(np.nanmean(e.t_peak_ms ** 2))),
                         height_rms_pct=float(np.sqrt(np.nanmean(e.height_pct ** 2))),
                         slope_rms_pct=float(np.sqrt(np.nanmean(e.maxslope_pct ** 2))),
                         area_rms_pct=float(np.sqrt(np.nanmean(e.area_pct ** 2)))))
    return pd.DataFrame(rows)


def fig_sweep_and_response(sweep, fname):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].plot(sweep.fc, sweep.rmse_vs_ref, "o-", label="waveform rms error vs S1")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("cut-off (Hz)")
    ax[0].axvline(FC, color="grey", ls=":")
    ax[0].set_title("Waveform error vs cut-off:\nnoise leaks (high fc) vs upstroke distorted (low fc)")
    ax[1].plot(sweep.fc, sweep.t_peak_rms_ms, "o-", label="peak time (ms)")
    ax[1].plot(sweep.fc, sweep.height_rms_pct, "s-", label="height (%)")
    ax[1].plot(sweep.fc, sweep.slope_rms_pct, "^-", label="max slope (%)")
    ax[1].plot(sweep.fc, sweep.area_rms_pct, "d-", label="area (%)")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("cut-off (Hz)")
    ax[1].axvline(FC, color="grey", ls=":")
    ax[1].legend()
    ax[1].set_title("Descriptor rms error vs cut-off")
    sos = L.butter_sos("low", FC, 4)
    w, h = signal.sosfreqz(sos, worN=2048, fs=FS)
    _, gd = signal.group_delay(signal.sos2tf(sos), w=2048, fs=FS)
    ax[2].plot(w, 20 * np.log10(np.abs(h) ** 2 + 1e-12), label="zero-phase |H|^2 (dB)")
    ax[2].plot(w, 20 * np.log10(np.abs(h) + 1e-12), "--", label="causal |H| (dB)")
    ax[2].set_ylim(-120, 5)
    ax[2].set_xlim(0, 100)
    ax2 = ax[2].twinx()
    ax2.plot(w, gd / FS * 1000, color="r", lw=0.8, label="causal group delay (ms)")
    ax2.set_ylim(0, 70)
    ax2.set_ylabel("ms", color="r")
    ax[2].set_title(f"Filter response, fc = {FC:.0f} Hz")
    ax[2].legend(loc="lower left")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_residual(t_rel, res, fname):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].plot(t_rel, res["mean_residual_curve"], color="#d62728")
    ax[0].set_title(f"Pulse-aligned mean of (raw - filtered), N={res['n_pulses']}\n"
                    f"max z = {res['max_z']:.1f}  (noise-only expectation ~ 3-4)")
    if "mean_distortion_curve" in res:
        ax[1].plot(t_rel, res["mean_distortion_curve"], color="#1f77b4")
        ax[1].set_title("Pulse-aligned mean of (filtered - S1): deterministic distortion left by the filter")
    for a in ax:
        a.set_xlabel("s from systolic anchor")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def verdict(chosen_row, raw_row, rf, res):
    """Evaluate the pre-registered failure criteria with the measured numbers."""
    checks = {
        "median |peak-time shift| <= 5 ms": chosen_row["t_peak_ms med"] <= 5,
        "in-band power change < 0.1 dB": abs(rf["inband_power_change_dB"]) < 0.1,
        "area error < 3 % (median |err|)": chosen_row["area_pct med"] < 3,
        "out-of-band power falls >= 40 dB": rf["oob_power_change_dB"] <= -40,
        "slope error not > 15 % below reference (bias)": chosen_row["maxslope_pct bias"] > -15,
        "height bias <= 3 %": abs(chosen_row["height_pct bias"]) <= 3,
        "no pulse became unmeasurable": chosen_row["n_unmeasurable"] <= raw_row["n_unmeasurable"],
        "pulse-locked residual < 5 sigma beyond noise":
            res["max_z"] < 5.0,        # white-noise max over ~160 bins is itself ~3-4
        "descriptor error falls >= 5x (slope)": chosen_row["maxslope_pct med"] * 5 <= raw_row["maxslope_pct med"],
    }
    return checks


def main(rid="S3"):
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 50)
    recs = L.load_recordings(DATA)
    raw, ref, t = recs[rid].x, recs["S1"].x, recs[rid].t
    anchors = L.detect_beats(ref)               # same pulses for every method
    print(f"\nQ1B on {rid}.  Pulses analysed: {len(anchors)} anchors from the S1 pseudo-reference.")
    print("\n[1] Pre-registered expectations")
    for k, v in PREREG.items():
        print(" ", k)
        for s in v:
            print("    -", s)

    methods = make_methods(raw, rid)
    tab, per_beat, f_ref, ok = all_pulse_table(methods, ref, anchors)
    tab.to_csv(os.path.join(OUT, f"q1b_{rid}_method_comparison.csv"), index=False)
    print("\n[2-4] ALL pulses, no exclusions (errors vs reference; 'bias' = signed median)")
    show = ["method", "n_fail_any_tol", "n_unmeasurable", "t_peak_ms med", "t_peak_ms max",
            "t_peak_ms SIGNED median", "t_maxslope_ms med|err|", "t_maxslope_ms SIGNED median",
            "height_pct med", "height_pct bias", "fwhm_ms med", "area_pct med", "area_pct bias",
            "maxslope_pct med", "maxslope_pct bias"]
    print(tab[show].to_string(index=False))

    chosen = f"ZP-LP{FC:.0f} (chosen)"
    if rid == "S4":
        chosen = "notch20 + ZP-LP15"
    filt = methods[chosen]
    # which pulses still fail a tolerance after the chosen method?  (do not hide them)
    e_c = per_beat[chosen][1]
    bad = e_c[((e_c.abs() > pd.Series(TOL)).any(axis=1)) | e_c.isna().any(axis=1)]
    if len(bad):
        when = f_ref.anchor_s[ok].reset_index(drop=True).loc[bad.index.map(lambda i: list(e_c.index).index(i))]
        print("\n    Pulses still outside tolerance after the chosen method (kept in all statistics):")
        print(pd.concat([when.rename("t_s").round(2).reset_index(drop=True), bad.reset_index(drop=True).round(1)], axis=1).to_string(index=False))
    # --- same pulse -------------------------------------------------------------------------
    pulse_idx = int(np.argmin(np.abs(anchors / FS - 3.52)))      # the pulse at 3.5 s
    anchor = int(anchors[pulse_idx])
    card = pulse_card(raw, filt, ref, anchor)
    card.to_csv(os.path.join(OUT, f"q1b_{rid}_same_pulse.csv"))
    print(f"\n[3] SAME pulse (anchor {anchor / FS:.2f} s) before / after / reference")
    print(card.to_string())
    fig_before_after(t, raw, filt, ref, anchor, card, f"fig6_{rid}_before_after.png")
    fig_feature_errors(per_beat, ["raw", chosen, f"causal LP{FC:.0f}", "SavGol 21/3", "notch60 only"],
                       f"fig7_{rid}_feature_errors.png")

    # --- reference-free checks ----------------------------------------------------------------
    rf = reference_free_checks(raw, filt)
    res, t_rel = pulse_locked_residual(raw, filt, anchors, ref)
    fig_residual(t_rel, res, f"fig8_{rid}_pulse_locked_residual.png")
    print("\n[5] Reference-free spectral checks:", rf)
    print(f"    pulse-locked residual: N={res['n_pulses']}  max z={res['max_z']:.1f}  "
          f"max |mean(raw-filt)|={res['max_mean_residual']:.4f}  "
          f"max |mean(filt-ref)|={res.get('max_mean_distortion_vs_ref', np.nan):.4f}")

    # --- sensitivity -------------------------------------------------------------------------
    sweep = cutoff_sweep(raw, ref, anchors, [6, 8, 10, 12, 15, 18, 20, 25, 30])
    sweep.to_csv(os.path.join(OUT, f"q1b_{rid}_cutoff_sweep.csv"), index=False)
    fig_sweep_and_response(sweep, f"fig9_{rid}_cutoff_sweep_and_response.png")
    print("\n[6] Cut-off sweep (zero-phase)")
    print(sweep.round(4).to_string(index=False))
    best = sweep.loc[sweep.rmse_vs_ref.idxmin(), "fc"]
    print(f"    minimum waveform error at fc = {best:g} Hz (chosen {FC:g} Hz)")

    # --- verdict -----------------------------------------------------------------------------
    c_row = tab[tab.method == chosen].iloc[0]
    r_row = tab[tab.method == "raw"].iloc[0]
    checks = verdict(c_row, r_row, rf, res)
    print("\n[7] Verdict against the pre-registered criteria")
    for k, v in checks.items():
        print(f"   [{'PASS' if v else 'FAIL'}] {k}")
    print("\n   Timing bias: smoothing moves the systolic peak LATER by "
          f"{c_row['t_peak_ms SIGNED median']:+.1f} ms (signed median) although the filter has zero phase delay;")
    print(f"   the time of the max upstroke slope moves by {c_row['t_maxslope_ms SIGNED median']:+.1f} ms - "
          "prefer it (or a fixed, documented offset) when ABSOLUTE timing matters, e.g. pulse transit time.")
    print("\n   Still uncertain / not verifiable from this file:")
    for s in (
        "S1 is a pseudo-reference (same pulse train, not an independent sensor); a simultaneous ECG/"
        "chest-strap or a second PPG channel would be an independent truth.",
        "FWHM is fragile on pulses with a secondary peak: where the half-height level falls near the "
        "dicrotic notch a 1-sample change flips the crossing.  Treat as 'not reliably measurable'.",
        "Zero-phase filtering uses future samples (non-causal): not usable as-is for real-time "
        "display; a linear-phase FIR with its known delay removed is the streaming equivalent.",
        "Only one noise realisation / one subject / 30 s.  The 25-50 Hz noise band is separated from "
        "the pulse band here; if real motion noise overlapped 0.5-8 Hz no LTI filter could fix it.",
        "Edge behaviour: first/last 0.3 s are not evaluated (the record ends with a step+frozen tail).",
    ):
        print("    -", s)
    return tab, checks


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "S3")
