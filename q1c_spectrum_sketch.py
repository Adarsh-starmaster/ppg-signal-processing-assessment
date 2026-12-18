"""
Q1C - spectrum + sampling thought experiment.

Scenario  : useful PPG content up to 30 Hz, a PERIODIC disturbance at 10 Hz, motion 0.5-2 Hz,
            sampled at 200 Hz with NO analog pre-filter.
Deliverables
  fig10_q1c_sketch.png        labeled sketch of the OBSERVED 0-100 Hz spectrum
  fig11_q1c_simulation.png    numerical check of the sketch (acquire with / without anti-alias)
  q1c_filter_priorities.csv   which filter, what it can fix, what it can damage

Run:  python q1c_spectrum_sketch.py
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
FS = 200.0


def fold(f, fs=FS):
    """Frequency at which a component of true frequency f appears after sampling at fs."""
    r = np.mod(f, fs)
    return np.where(r > fs / 2, fs - r, r)


# --------------------------------------------------------------------------- #
# A. The sketch
# --------------------------------------------------------------------------- #
def sketch():
    fig, ax = plt.subplots(figsize=(14, 7))
    f = np.linspace(0.3, 100, 2000)
    env = 10 ** (-0.045 * f)                            # schematic decaying PPG spectrum
    m = f <= 30
    ax.fill_between(f[m], 1e-4, env[m], color="#4caf50", alpha=0.25)
    ax.semilogy(f[m], env[m], color="#2e7d32", lw=1.5)
    for k in range(1, 25):                              # pulse harmonics of a ~72 bpm pulse
        ax.vlines(1.2 * k, 1e-4, 10 ** (-0.045 * 1.2 * k) * 0.9, color="#2e7d32", lw=0.8)
    ax.text(15.5, 2e-3, "USEFUL PPG: fundamental ~0.7-3 Hz\n+ harmonics up to 30 Hz (green stems)", color="#1b5e20",
            fontsize=10, ha="center", bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.axvspan(0.5, 2.0, color="#ff9800", alpha=0.35)
    ax.annotate("MOTION 0.5-2 Hz\n(overlaps the pulse\nfundamental)", (1.2, 1.5), (0.6, 40),
                color="#e65100", fontsize=10, va="top", arrowprops=dict(arrowstyle="->", color="#e65100"))
    for k in range(1, 11):                              # 10 Hz periodic disturbance + harmonic comb
        top = 2.0 / k
        ax.vlines(10 * k, 1e-4, top, color="#c62828", lw=3.2 if k == 1 else 1.8, ls="-" if k == 1 else "--")
    ax.text(10, 2.4, "10 Hz\ndisturbance", color="#c62828", ha="center", fontsize=10, va="bottom")
    ax.annotate("harmonics 20, 30 Hz:\nINSIDE the useful band", (25, 0.8), (22, 14), color="#c62828", fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#c62828"))
    ax.text(66, 0.012, "harmonics 40 ... 100 Hz: outside the band (a low-pass removes them)\n"
                      "harmonics at 110 ... 190 Hz fold back ONTO the same comb (110->90, ... 190->10)",
            color="#c62828", fontsize=9, ha="center", bbox=dict(fc="white", ec="none", alpha=0.9))
    ax.plot([10.9], [0.9], "v", color="#6a1b9a", ms=9)
    ax.annotate("alias of a 190 Hz or 210 Hz source:\nlands at 10 Hz, identical to the real line", (10.9, 0.9),
                (45, 14), color="#6a1b9a", fontsize=9, arrowprops=dict(arrowstyle="->", color="#6a1b9a"))
    ax.vlines(fold(137.0), 1e-4, 0.3, color="#6a1b9a", lw=2.4)
    ax.annotate("137 Hz source appears at 63 Hz\n(mirror about Nyquist)", (63, 0.3), (72, 3),
                color="#6a1b9a", fontsize=9, arrowprops=dict(arrowstyle="->", color="#6a1b9a"))
    ax.axvline(100, color="k", lw=1.5)
    ax.text(99.3, 3e-4, "Nyquist 100 Hz\n(fold line)", ha="right", fontsize=9)
    ax.axvspan(30, 100, color="grey", alpha=0.08)
    ax.text(52, 2.2e-4, "above 30 Hz there is no PPG content, so a digital low-pass is safe here -\n"
                        "but only for components that really are above the band", ha="center", fontsize=9, color="dimgrey", bbox=dict(fc="white", ec="none", alpha=0.9))
    ax.set_xlim(0, 101)
    ax.set_ylim(1e-4, 60)
    ax.set_xlabel("observed frequency (Hz), fs = 200 Hz")
    ax.set_ylabel("schematic amplitude (log)")
    ax.set_title("Q1C - what the 200 Hz stream shows when there is NO analog anti-alias filter")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig10_q1c_sketch.png"), dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# B. Simulation that checks the sketch
# --------------------------------------------------------------------------- #
def make_analog(fs_hi=4000, dur=30.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(fs_hi * dur)
    t = np.arange(n) / fs_hi
    # PPG-like: two Gaussians per beat at 72 bpm with a little variability
    beats = np.cumsum(rng.normal(0.83, 0.02, 60))
    ppg = np.zeros(n)
    for b in beats:
        ppg += np.exp(-0.5 * ((t - b - 0.12) / 0.045) ** 2) + 0.45 * np.exp(-0.5 * ((t - b - 0.38) / 0.07) ** 2)
    # motion: band-limited noise 0.5-2 Hz
    m = signal.sosfiltfilt(signal.butter(4, [0.5, 2.0], "band", fs=fs_hi, output="sos"), rng.normal(size=n))
    motion = 0.25 * m / np.std(m)
    # 10 Hz periodic (non-sinusoidal) disturbance: square wave -> odd harmonics 10,30,50,...
    sq = 0.08 * signal.square(2 * np.pi * 10 * t)
    # an out-of-band flicker at 190 Hz (e.g. lamp/LED driver harmonic) that is NOT part of the story
    flick = 0.05 * np.sin(2 * np.pi * 190 * t)
    return t, ppg, motion, sq, flick


def acquire(x_hi, fs_hi, fs=FS, antialias=True):
    """Sample at fs. antialias=True: 8th-order Butterworth at 0.4*fs (a real analog/decimation
    filter). antialias=False: pick every k-th sample (an ADC with no prefilter)."""
    k = int(fs_hi // fs)
    if antialias:
        x_hi = signal.sosfiltfilt(signal.butter(8, 0.4 * fs, "low", fs=fs_hi, output="sos"), x_hi)
    return x_hi[::k]


def spectrum_db(x, fs=FS):
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft((x - x.mean()) * w)) * 2 / w.sum()
    return np.fft.rfftfreq(len(x), 1 / fs), 20 * np.log10(X + 1e-12)


def simulate():
    fs_hi = 4000
    t, ppg, motion, sq, flick = make_analog(fs_hi)
    analog = ppg + motion + sq + flick
    x_no = acquire(analog, fs_hi, antialias=False)
    x_aa = acquire(analog, fs_hi, antialias=True)
    f, s_no = spectrum_db(x_no)
    _, s_aa = spectrum_db(x_aa)
    f_true, s_true = spectrum_db(acquire(ppg + motion + sq, fs_hi, antialias=True))

    # numeric check of the fold formula
    checks = pd.DataFrame({"true component (Hz)": [10, 30, 50, 70, 90, 110, 130, 150, 190, 210],
                           "appears at (Hz)": fold(np.array([10, 30, 50, 70, 90, 110, 130, 150, 190, 210]))})
    # measured line heights at 10, 30, 50, 70, 90 Hz (square-wave odd harmonics) with / without AA
    rows = []
    for f0 in (10, 30, 50, 70, 90):
        i = np.argmin(np.abs(f - f0))
        sl = slice(i - 2, i + 3)
        rows.append(dict(line_Hz=f0, no_prefilter_dB=round(float(s_no[sl].max()), 1),
                         with_antialias_dB=round(float(s_aa[sl].max()), 1),
                         no_disturb_alias_reference_dB=round(float(s_true[sl].max()), 1)))
    lines = pd.DataFrame(rows)
    lines["change_caused_by_aliasing_dB"] = (lines.no_prefilter_dB - lines.with_antialias_dB).round(1)  # can be + or -

    fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for a, s, ttl in ((ax[0], s_no, "NO analog pre-filter: 190 Hz flicker and 110-190 Hz harmonics are aliased into 10-90 Hz"),
                      (ax[1], s_aa, "WITH anti-alias filter before decimation (8th-order, 80 Hz)"),
                      (ax[2], s_true, "ideal: only PPG + motion + the real 10 Hz square-wave disturbance")):
        a.plot(f, s, lw=0.8)
        a.set_ylabel("dB")
        a.set_title(ttl)
        a.set_ylim(-110, 10)
        a.axvspan(0, 30, color="green", alpha=0.07)
        a.axvspan(0.5, 2, color="orange", alpha=0.2)
        for k in (10, 30, 50, 70, 90):
            a.axvline(k, color="r", ls=":", lw=0.6)
        a.grid(alpha=0.3)
    ax[0].annotate("10 Hz line height is WRONG (here 6 dB low: the 190 Hz alias lands in anti-phase);\nharmonics 110-190 Hz also fold onto 90...10 Hz. Sign of the error depends on phase.", (10, -26), (22, -8),
                   arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax[2].set_xlabel("Hz (green = useful band 0-30, orange = motion 0.5-2 Hz, red dotted = odd harmonics of 10 Hz)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig11_q1c_simulation.png"), dpi=130)
    plt.close(fig)
    return checks, lines


# --------------------------------------------------------------------------- #
# C. Filter plan
# --------------------------------------------------------------------------- #
PLAN = [
    dict(priority=1, where="analog / ADC front-end (BEFORE sampling)",
         filter="anti-alias low-pass (or oversample at >=1 kHz, digital decimation with FIR)",
         removes="everything above 100 Hz that would otherwise fold into 0-100 Hz (e.g. the 190/210 Hz alias of 10 Hz)",
         may_damage="nothing in the 0-30 Hz band if corner >= ~60 Hz",
         why="after sampling an alias is mathematically identical to a real 10 Hz component: NO later filter can tell them apart"),
    dict(priority=2, where="optical front-end / firmware",
         filter="ambient-light rejection + synchronous (lock-in) demodulation of the LED drive; log/measure the 10 Hz source",
         removes="periodic ambient/LED-driver disturbance at its source",
         may_damage="-", why="cheapest way to prevent the 10 Hz comb inside the useful band (10, 20, 30 Hz overlap real PPG)"),
    dict(priority=3, where="digital, zero-phase / linear-phase FIR or Butterworth",
         filter="low-pass ~15-30 Hz (choose from the signal, not by habit)",
         removes="harmonics of the disturbance above the pulse band (40-100 Hz) and broadband noise",
         may_damage="upstroke sharpness / max slope / peak height if the cut-off is too low (Q1B sweep)",
         why="removes only what is genuinely outside the information band"),
    dict(priority=4, where="digital, narrow zero-phase notch (Q ~ 20-30) at 10 Hz (and 20, 30 Hz if present)",
         filter="notch / adaptive comb",
         removes="the 10 Hz line and its harmonics INSIDE the band",
         may_damage="the true PPG energy at 10, 20, 30 Hz (small but not zero); ringing if Q too high or the line drifts",
         why="only choice for in-band lines; verify with and without that the measurement does not change"),
    dict(priority=5, where="digital high-pass 0.05-0.3 Hz (slow baseline) ",
         filter="gentle zero-phase high-pass",
         removes="baseline wander and DC drift well below the heart-rate fundamental",
         may_damage="diastolic decay shape/area if the corner is too close to the fundamental (>= ~0.5 Hz is too close)",
         why="motion at 0.5-2 Hz overlaps the pulse fundamental; no linear filter can separate them"),
    dict(priority=6, where="sensor fusion / quality gate",
         filter="accelerometer-referenced adaptive filter (LMS/RLS), or flag windows as Review/Reject",
         removes="motion that overlaps the pulse band, using a second sensor as the reference",
         may_damage="can create plausible-looking but false pulses if the reference is poor",
         why="the only honest way to treat overlapping components: measure them earlier, or reject the window"),
]


def main():
    sketch()
    print("saved outputs/fig10_q1c_sketch.png")
    checks, lines = simulate()
    print("saved outputs/fig11_q1c_simulation.png")
    pd.set_option("display.width", 200)
    print("\nFold formula (fs = 200 Hz): true frequency -> observed frequency")
    print(checks.T.to_string(header=False))
    print("\nSimulated line heights (10 Hz square-wave disturbance + a 190 Hz flicker):")
    print(lines.to_string(index=False))
    pd.DataFrame(PLAN).to_csv(os.path.join(OUT, "q1c_filter_priorities.csv"), index=False)
    print("\nFilter priorities:")
    for p in PLAN:
        print(f" {p['priority']}. {p['filter']}  [{p['where']}]\n      removes: {p['removes']}\n"
              f"      may damage: {p['may_damage']}\n      why: {p['why']}")


if __name__ == "__main__":
    main()
