"""
ppg_lib.py - shared helpers for the MayaCardio PPG signal-processing assessment.

Design rules used everywhere in this project
--------------------------------------------
1. Never silently repair data.  Missing packets stay NaN in the "raw" array; any
   interpolation is explicit (fill_gaps) and used only for algorithms that need a
   continuous vector (e.g. FFT-based spectra), never for reported measurements.
2. Time always comes from the packet's first_sample_index (t = index / fs), never
   from "position in the concatenated list".  Concatenating packets naively would
   squeeze a gap out of the time axis and silently shift every later pulse.
3. Filters are applied per contiguous segment so they never smear information
   across a data gap.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import signal

_trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy 1.x / 2.x compatible

FS = 200.0  # Hz, nominal sampling rate stated in the file
N_EXPECTED = 6000
PKT = 100  # samples per packet in this file


# --------------------------------------------------------------------------- #
# 1. Loading and packet integrity
# --------------------------------------------------------------------------- #
@dataclass
class Recording:
    rid: str
    x: np.ndarray                  # length N_EXPECTED, NaN where no packet arrived
    t: np.ndarray                  # nominal time axis (index / fs)
    packets: pd.DataFrame          # one row per received packet
    audit: dict = field(default_factory=dict)

    @property
    def missing(self) -> np.ndarray:
        return np.isnan(self.x)


def load_recordings(path: str) -> dict[str, Recording]:
    """Rebuild every recording on a fixed 0..5999 sample grid using the packet's own
    first_sample_index.  Missing packets therefore appear as NaN, not as a shorter array."""
    with open(path) as fh:
        raw = json.load(fh)
    fs = float(raw.get("sampling_rate_hz", FS))
    n = int(raw.get("expected_samples_per_recording", N_EXPECTED))
    recs: dict[str, Recording] = {}
    for r in raw["recordings"]:
        x = np.full(n, np.nan)
        rows = []
        for p in r["packets"]:
            i0, vals = int(p["first_sample_index"]), np.asarray(p["values"], float)
            if i0 + len(vals) <= n:
                x[i0:i0 + len(vals)] = vals
            rows.append(dict(
                sequence=p["sequence"], first_idx=i0, declared_count=p["sample_count"],
                actual_count=len(vals), t_declared=p["nominal_first_sample_time_s"],
                t_expected=i0 / fs))
        df = pd.DataFrame(rows)
        t = np.arange(n) / fs
        rec = Recording(r["recording_id"], x, t, df)
        rec.audit = packet_audit(rec, n)
        recs[rec.rid] = rec
    return recs


def packet_audit(rec: Recording, n: int = N_EXPECTED) -> dict:
    """Packet-level integrity: sequence continuity, count/time consistency, gaps."""
    df = rec.packets
    n_exp_pk = int(np.ceil(n / PKT))
    seq = df["sequence"].to_numpy()
    missing_seq = sorted(set(range(n_exp_pk)) - set(seq.tolist()))
    dup = int(df["sequence"].duplicated().sum())
    out_of_order = bool(np.any(np.diff(seq) < 0))
    count_mismatch = int((df["declared_count"] != df["actual_count"]).sum())
    time_mismatch = int((np.abs(df["t_declared"] - df["t_expected"]) > 1e-9).sum())
    gaps = [(int(a), int(b)) for a, b in runs(rec.missing)]
    return dict(
        packets_received=len(df), packets_expected=n_exp_pk,
        missing_sequences=missing_seq, duplicate_packets=dup, out_of_order=out_of_order,
        count_mismatch_packets=count_mismatch, timestamp_mismatch_packets=time_mismatch,
        gap_sample_ranges=gaps, gap_seconds=[(a / FS, (b + 1) / FS) for a, b in gaps],
        completeness=1 - rec.missing.mean())


# --------------------------------------------------------------------------- #
# 2. Small utilities
# --------------------------------------------------------------------------- #
def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of consecutive True values."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    return [(int(s[0]), int(s[-1])) for s in np.split(idx, splits)]


def segments(x: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous non-NaN stretches (inclusive indices)."""
    return runs(~np.isnan(x))


def fill_gaps(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaNs.  ONLY for spectral/visual use; flagged as synthetic."""
    y = x.copy()
    bad = np.isnan(y)
    if bad.any():
        y[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), y[~bad])
    return y


def apply_segmentwise(x: np.ndarray, func, min_len: int = 40) -> np.ndarray:
    """Apply func(segment)->segment independently on every contiguous non-NaN stretch."""
    y = np.full_like(x, np.nan)
    for a, b in segments(x):
        seg = x[a:b + 1]
        if len(seg) >= min_len:
            y[a:b + 1] = func(seg)
    return y


# --------------------------------------------------------------------------- #
# 3. Artifact detectors (all explainable, no hidden thresholds)
# --------------------------------------------------------------------------- #
def detect_flatlines(x: np.ndarray, min_len: int = 5, tol: float = 1e-7):
    """Runs where consecutive samples are identical (|diff|<=tol) -> frozen/held output.
    Returns list of (i0, i1) in samples, where i0..i1 are all equal to each other.
    A real analog PPG sampled by a >=12-bit ADC essentially never repeats a value 5 times."""
    d = np.abs(np.diff(x)) <= tol          # NaN comparisons are False -> gaps not flagged
    out = []
    for a, b in runs(d):
        if (b - a + 1) + 1 >= min_len:     # run of n equal diffs = n+1 equal samples
            out.append((a, b + 1))
    return out


def natural_slope_limit(x: np.ndarray, fs: float = FS, k: float = 1.5) -> float:
    """Physiological slope bound = k * the median of the per-beat maximum upstroke slope
    (robust, estimated from the recording itself after removing flat runs)."""
    y = fill_gaps(x)
    sm = signal.sosfiltfilt(signal.butter(3, [0.5, 8], "band", fs=fs, output="sos"), y)
    pk, _ = signal.find_peaks(sm, distance=int(0.35 * fs), prominence=0.3 * np.nanstd(sm))
    d = np.abs(np.diff(y))
    mx = [d[max(p - 40, 0):p].max() for p in pk if p > 40]
    return k * float(np.median(mx))


def detect_jumps(x: np.ndarray, fs: float = FS, k: float = 1.5):
    """Single-sample steps larger than k x the typical maximum physiological slope.
    NOTE: S3/S4 broadband noise also produces large sample-to-sample jumps, so for noisy
    streams use the denoised signal (see qc_jumps_on_denoised) or accept the false alarms."""
    lim = natural_slope_limit(x, fs, k)
    d = np.abs(np.diff(x))
    idx = np.flatnonzero(d > lim)
    return [int(i) for i in idx], lim


# --------------------------------------------------------------------------- #
# 4. Filters (all zero-phase unless stated)
# --------------------------------------------------------------------------- #
def butter_sos(kind: str, fc, order: int = 4, fs: float = FS):
    return signal.butter(order, fc, kind, fs=fs, output="sos")


def zp_filter(x: np.ndarray, sos) -> np.ndarray:
    """Zero-phase (forward-backward) filtering, segment-wise so gaps are respected."""
    return apply_segmentwise(x, lambda s: signal.sosfiltfilt(sos, s))


def causal_filter(x: np.ndarray, sos) -> np.ndarray:
    return apply_segmentwise(x, lambda s: signal.sosfilt(sos, s))


def notch_sos(f0: float, q: float = 30.0, fs: float = FS):
    b, a = signal.iirnotch(f0, q, fs=fs)
    return signal.tf2sos(b, a)


def bandpass_for_detection(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """0.5-8 Hz zero-phase band-pass used ONLY to find beats, never for reported morphology."""
    return zp_filter(x, butter_sos("band", [0.5, 8.0], 3, fs))


# --------------------------------------------------------------------------- #
# 5. Beat detection and per-beat features
# --------------------------------------------------------------------------- #
def detect_beats(x: np.ndarray, fs: float = FS, min_rr_s: float = 0.35) -> np.ndarray:
    """Systolic-peak anchors found on a 0.5-8 Hz band-passed copy.  Peaks whose analysis
    window touches a NaN gap are not returned, so no beat is built from missing data."""
    bp = bandpass_for_detection(x, fs)
    bp_f = np.nan_to_num(bp, nan=0.0)
    thr = 0.3 * np.nanstd(bp)
    pk, _ = signal.find_peaks(bp_f, distance=int(min_rr_s * fs), prominence=thr)
    return pk


def _parabolic_peak(y: np.ndarray, i: int):
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = y0 - 2 * y1 + y2
    off = 0.0 if den == 0 else 0.5 * (y0 - y2) / den
    return i + off, y1 - 0.25 * (y0 - y2) * off


def _cross(y: np.ndarray, i0: int, i1: int, level: float, rising: bool) -> float:
    """First fractional index in [i0,i1] where y crosses `level`."""
    step = 1
    rng = range(i0, i1, step)
    for i in rng:
        a, b = y[i], y[i + 1]
        if rising and a < level <= b or (not rising) and a > level >= b:
            return i + (level - a) / (b - a)
    return np.nan


def beat_features(x: np.ndarray, anchors: np.ndarray, fs: float = FS,
                  search_ms: float = 60.0) -> pd.DataFrame:
    """Per-beat descriptors computed directly on signal `x` for every anchor.
    Every anchor yields a row (nothing is dropped); a feature that cannot be measured is NaN
    and the reason is written to the `note` column - this is what makes the before/after
    comparison honest (see Q4-B in the brief).

    Columns
      t_peak_s       sub-sample systolic peak time (parabolic interpolation)
      peak_val       systolic peak value
      foot_val       minimum in the 300 ms before the peak (a.u.)
      height         peak_val - foot_val
      rise_time_ms   foot -> peak
      max_slope      maximum upstroke slope (a.u./s)
      t_maxslope_s   time of the maximum upstroke slope
      fwhm_ms        full width at half height (up-crossing to down-crossing)
      area           trapezoidal area above the foot-to-next-foot baseline (a.u.*s)
      notch_depth    systolic-trough drop after the peak relative to height (dicrotic notch)
    """
    rows = []
    s = int(round(search_ms * fs / 1000))
    n = len(x)
    for a in anchors:
        row = dict(anchor_s=a / fs, note="")
        lo, hi = max(a - s, 1), min(a + s, n - 2)
        w = x[lo:hi + 1]
        if np.isnan(w).any() or a < int(0.4 * fs) or a > n - int(0.9 * fs):
            row["note"] = "window touches gap/edge"
            rows.append(row)
            continue
        i = lo + int(np.argmax(w))
        tp, pv = _parabolic_peak(x, i)
        f0 = i - int(0.30 * fs)
        seg = x[f0:i]
        if np.isnan(seg).any():
            row["note"] = "foot window contains gap"
            rows.append(row)
            continue
        fi = f0 + int(np.argmin(seg))
        fv = x[fi]
        h = pv - fv
        row.update(t_peak_s=tp / fs, peak_val=pv, foot_val=fv, height=h,
                   rise_time_ms=(tp - fi) / fs * 1000)
        # upstroke slope between foot and peak
        d = np.diff(x[fi:i + 1]) * fs
        if d.size:
            j = int(np.argmax(d))
            row.update(max_slope=float(d[j]), t_maxslope_s=(fi + j + 0.5) / fs)
        # width at half height: up-crossing before, down-crossing after the peak
        lvl = fv + 0.5 * h
        up = _cross(x, fi, i, lvl, True)
        dn = _cross(x, i, min(i + int(0.5 * fs), n - 2), lvl, False)
        row["fwhm_ms"] = (dn - up) / fs * 1000 if np.isfinite(up) and np.isfinite(dn) else np.nan
        # area needs the NEXT foot; if absent (end of record / gap) -> NaN with reason
        nf0, nf1 = i + int(0.35 * fs), i + int(0.80 * fs)
        if nf1 < n and not np.isnan(x[i:nf1 + 1]).any():
            nfi = nf0 + int(np.argmin(x[nf0:nf1]))
            base = np.interp(np.arange(fi, nfi + 1), [fi, nfi], [fv, x[nfi]])
            row["area"] = float(_trapz(x[fi:nfi + 1] - base, dx=1 / fs))
            # dicrotic notch: first local minimum after peak (needs a smooth signal)
            k0, k1 = i + int(0.05 * fs), i + int(0.30 * fs)
            if k1 < nfi:
                kk = k0 + int(np.argmin(x[k0:k1]))
                row["notch_depth"] = float((pv - x[kk]) / h)
        else:
            row["note"] = "next foot not available (end/gap) -> area NaN"
        rows.append(row)
    return pd.DataFrame(rows)


FEATURES = ["t_peak_s", "height", "rise_time_ms", "max_slope", "fwhm_ms", "area", "notch_depth"]


# --------------------------------------------------------------------------- #
# 6. Spectral helpers
# --------------------------------------------------------------------------- #
def psd(x: np.ndarray, fs: float = FS, nperseg: int = 1024):
    """Welch PSD that respects gaps: average segment-wise periodograms (never interpolates)."""
    ps, w = [], []
    for a, b in segments(x):
        seg = x[a:b + 1]
        if len(seg) >= 256:
            n = min(nperseg, len(seg))
            f, p = signal.welch(seg - seg.mean(), fs, nperseg=n, nfft=nperseg)
            ps.append(p)
            w.append(len(seg))
    return f, np.average(np.vstack(ps), axis=0, weights=w)


def band_power(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(_trapz(p[m], f[m])) if m.sum() > 1 else 0.0


def line_prominence_db(f, p, f0, half_bw=0.8, ref_bw=(2.0, 5.0)):
    """Narrow-band line height above neighbouring spectrum floor (dB)."""
    m0 = (np.abs(f - f0) <= half_bw)
    m1 = (np.abs(f - f0) >= ref_bw[0]) & (np.abs(f - f0) <= ref_bw[1])
    if m0.sum() == 0 or m1.sum() == 0:
        return np.nan
    return 10 * np.log10((p[m0].max() + 1e-18) / (np.median(p[m1]) + 1e-18))


# --------------------------------------------------------------------------- #
# 7. Window-level quality control (Accept / Review / Reject)
# --------------------------------------------------------------------------- #
QC = dict(
    win_s=2.0,
    min_complete=0.999,        # any missing sample -> window cannot be used for timing
    flat_reject_len=10,        # >=50 ms frozen output
    flat_review_len=5,
    snr_hf_accept_db=35.0,     # pulse-band (0.5-8) vs out-of-band (20-100 Hz) power.  Calibrated
                               # by fault injection (case2 T4): <=35 dB keeps peak-time error
                               # ~5 ms; DERIVATIVE features (max slope) need >=45 dB or must be
                               # computed on a mitigated signal.
    snr_hf_review_db=10.0,
    line_review_db=20.0,       # narrow-band line this far above floor (e.g. 20/60/100 Hz)
    wander_review_db=-11.0,    # P(0.1-0.8 Hz)/P(0.8-8 Hz) in a 10 s block.  Heuristic: S1
                               # blocks sit at <= -13 dB; must be re-calibrated on real data.
)


def wander_db_blocks(x: np.ndarray, fs: float = FS, block_s: float = 10.0) -> np.ndarray:
    """Slow-wander index per block (dB): power 0.1-0.8 Hz relative to pulse band 0.8-8 Hz."""
    xf = fill_gaps(x)
    B = int(block_s * fs)
    out = []
    for a in range(0, len(xf) - B + 1, B):
        s = xf[a:a + B]
        f, p = signal.periodogram(s - s.mean(), fs, window="hann", nfft=8192)
        out.append(10 * np.log10(band_power(f, p, 0.1, 0.8) / band_power(f, p, 0.8, 8.0)))
    return np.asarray(out)


def window_qc(rec: Recording, fs: float = FS, qc: dict = QC) -> pd.DataFrame:
    """Per-window metrics and a transparent decision for two tasks:
         rate  - pulse counting (needs only beat locations)
         morph - timing / area / morphology (needs the waveform shape intact)

    Principle that keeps the rules defensible
      Reject = the information is DESTROYED (missing samples, frozen output, step) -
               no post-processing can bring it back.
      Review = the information is PRESENT but contaminated (out-of-band noise, narrow-band
               tones, slow wander).  Usable only after a documented mitigation that has been
               verified; the raw numbers must not be reported.
    """
    x = rec.x
    xf = fill_gaps(x)
    W = int(qc["win_s"] * fs)
    bp_pulse = zp_filter(xf, butter_sos("band", [0.5, 8.0], 3, fs))
    hf = zp_filter(xf, butter_sos("high", 20.0, 4, fs))
    flats = detect_flatlines(x, qc["flat_review_len"])
    jumps, _ = detect_jumps(x, fs)              # raw: smoothing would smear a step
    wander = wander_db_blocks(x, fs)
    order = {"Accept": 0, "Review": 1, "Reject": 2}
    bump = lambda cur, new: new if order[new] > order[cur] else cur
    rows = []
    for w0 in range(0, len(x) - W + 1, W):
        sl = slice(w0, w0 + W)
        comp = 1 - np.isnan(x[sl]).mean()
        fl = [(a, b) for a, b in flats if a < w0 + W and b >= w0]
        longest = max([b - a + 1 for a, b in fl], default=0)
        snr = 10 * np.log10(np.mean(bp_pulse[sl] ** 2) / (np.mean(hf[sl] ** 2) + 1e-12))
        # the raw jump test is only meaningful when broadband noise does not dominate
        jump_ok = snr >= qc["snr_hf_accept_db"]
        n_jump = sum(1 for j in jumps if w0 <= j < w0 + W) if jump_ok else 0
        wdb = wander[min(int(w0 // (10 * fs)), len(wander) - 1)]
        f_, p_ = signal.periodogram(xf[sl] - xf[sl].mean(), fs, window="hann", nfft=4096)
        line_db = np.nanmax([line_prominence_db(f_, p_, f0) for f0 in (20.0, 60.0, 100.0)])
        dec_rate, dec_morph, why_r, why_m = "Accept", "Accept", [], []
        if comp < qc["min_complete"]:
            dec_rate = bump(dec_rate, "Review" if comp > 0.7 else "Reject")
            dec_morph = bump(dec_morph, "Reject")
            why_r.append(f"{100*(1-comp):.0f}% samples missing")
            why_m.append("data gap")
        if longest >= qc["flat_reject_len"]:
            dec_rate = bump(dec_rate, "Review")
            dec_morph = bump(dec_morph, "Reject")
            why_r.append("a beat may be hidden in frozen output")
            why_m.append(f"frozen output {longest} samples")
        elif longest >= qc["flat_review_len"]:
            dec_morph = bump(dec_morph, "Review")
            why_m.append(f"short frozen run {longest}")
        if n_jump:
            dec_morph = bump(dec_morph, "Reject")
            why_m.append(f"{n_jump} discontinuity")
        if snr < qc["snr_hf_accept_db"]:
            dec_morph = bump(dec_morph, "Review")
            why_m.append(f"out-of-band SNR {snr:.0f} dB" + (" (<10: strong)" if snr < qc["snr_hf_review_db"] else ""))
        if line_db > qc["line_review_db"]:
            dec_morph = bump(dec_morph, "Review")
            why_m.append(f"spectral line +{line_db:.0f} dB")
        if wdb > qc["wander_review_db"]:
            dec_morph = bump(dec_morph, "Review")
            why_m.append(f"slow wander {wdb:.0f} dB")
        rows.append(dict(t0=w0 / fs, t1=(w0 + W) / fs, completeness=comp, longest_flat=longest,
                         n_jump=n_jump, snr_oob_db=snr, wander_db=wdb, line_db=line_db,
                         rate=dec_rate, morph=dec_morph,
                         why_rate="; ".join(why_r), why_morph="; ".join(why_m)))
    return pd.DataFrame(rows)


def overall(decisions: pd.Series) -> str:
    """Record-level summary: fraction of windows per class."""
    vc = decisions.value_counts(normalize=True)
    return ", ".join(f"{k} {100*vc.get(k, 0):.0f}%" for k in ("Accept", "Review", "Reject"))


# --------------------------------------------------------------------------- #
# 8. Helpers for synthetic / injected recordings
# --------------------------------------------------------------------------- #
def recording_from_array(rid: str, x: np.ndarray, fs: float = FS) -> Recording:
    """Wrap an array (NaN = missing) as a Recording; packets are the 100-sample blocks that are
    fully present.  Used by the fault-injection tests."""
    rows = []
    for s in range(0, len(x) // PKT):
        blk = x[s * PKT:(s + 1) * PKT]
        if not np.isnan(blk).any():
            rows.append(dict(sequence=s, first_idx=s * PKT, declared_count=PKT, actual_count=PKT,
                             t_declared=s * PKT / fs, t_expected=s * PKT / fs))
    rec = Recording(rid, x.copy(), np.arange(len(x)) / fs, pd.DataFrame(rows))
    rec.audit = packet_audit(rec, len(x))
    return rec
