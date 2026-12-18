# MayaCardio PPG assessment - written answers (DRAFT)

> **Read this first.** This is a draft built from the code in this folder; every number below is printed by `run_all.py` (see `outputs/*_log.txt`). You will be asked to explain and adapt one part in the interview, so read the code for the part you pick, re-run it, and rewrite the text in your own words. Sections 1-2 below are filled from what you told me; anything marked **[TO FILL]** is something only you can write.

## 1. Candidate information

| Candidate detail | Response |
|---|---|
| Full name | Adarsh Singh |
| Current location (City/State) | Kurukshetra, Haryana |
| Willingness to work from Delhi / NCR | Yes |
| Earliest possible start date | 1 January 2027 |
| Expected compensation | 15 LPA |
| GitHub / GitLab / portfolio link | https://github.com/Adarsh-starmaster |
| LinkedIn profile | (not provided) |
| Resume attached | No |
| A notable accomplishment that you are proud of, and 2-3 challenges you solved towards it | **[TO FILL]** one short paragraph, then 2-3 challenges |

## 2. Build experience

Each project needs the same four lines. Names are as you gave them; everything else is for you to write, because I do not know what you built.

**Project 1: Intelligent Real-Time Surveillance System (YOLO detection, persistent tracking, rule-based event analysis)**
- Name / intended user / problem solved: B.Tech project at the Department of Computer Engineering, NIT Kurukshetra (supervisor: Dr. R. K. Aggarwal). Intended for CCTV operators and security staff, who cannot watch large volumes of video continuously. Frame-level object detection only says what is in a frame, not where something moves over time, how long it stays, or whether a crossing or a stationary object is an event. The system links detection to event-level monitoring: line-crossing counts, restricted-zone intrusion, loitering and abandoned-object alerts, with snapshots, annotated video and logs as evidence.
- My specific contribution (and what others did): I did the entire coding: the detection and tracking loop, the four rule modules (line counting, restricted zone, loitering, abandoned object), snapshot/video/log/SQLite persistence and batch processing. One teammate trained the model; another did the testing. Dr. R. K. Aggarwal supervised.
- Stage reached / tools / link: Working modular prototype. Python, OpenCV (frame acquisition, overlays, .avi output), Ultralytics YOLO (`yolo26n.pt`) with persistent tracking (`persist=True`), SQLite, timestamped .jpg snapshots and a runtime event log; batch processing over a dataset directory. Rule-based by design: no trained crime classifier, pose model, dashboard or outbound alerts. https://github.com/Adarsh-starmaster/Intelligent-_Real_Time_Surveliance
- Most important failure, correction or lesson learned: **[TO FILL]** one real problem you hit (e.g. track IDs switching, false alerts from thresholds, a bug in a rule) and how you fixed it.

**Project 2: Twitter Sentimental**
- Name / intended user / problem solved: **[TO FILL]** who it is for and what problem it solves.
- My specific contribution (and what others did): I designed the whole project. RamKrishna trained the model.
- Stage reached / tools / link: **[TO FILL]**
- Most important failure, correction or lesson learned: **[TO FILL]**

**Project 3: Ecommerce Website**
- Name / intended user / problem solved: **[TO FILL]** who the shoppers or sellers are and what it solves.
- My specific contribution (and what others did): I built the whole e-commerce website on my own.
- Stage reached / tools / link: **[TO FILL]** tech stack (front end, back end, database), how far it got, and the repo or live link.
- Most important failure, correction or lesson learned: **[TO FILL]**

---

## Declared assumptions

- **Pseudo-reference.** After an 8 Hz low-pass, S2/S3/S4 differ from S1 by < 0.003 a.u. rms, so all streams share one pulse train. I use **S1 as a pseudo-reference only to quantify impact**, never to make QC decisions. It is not independent truth (S1 itself has slow baseline movement, three taller beats, and a corrupted tail).
- "Weight" in Q1B is read as **width**.
- **Hardware (Case 2), assumed:** reflective green-LED PPG, analog front-end with 16-24-bit ADC, **no analog pre-filter** (as in Q1C), MCU batches 100 samples per packet with a sequence number and sends over BLE/UART, mains is 50 Hz (India). ADC rail values are unknown, so the observed min/max stand in for rails.
- Thresholds in `ppg_lib.QC` are calibrated on this one file plus synthetic injections. They are starting points, not validated limits.

---

## Q1A - Observe, hypothesize, decide

**Packet audit first (before any DSP).** All streams have consistent timestamps and counts. **S5 is missing sequence ids 20 and 21 = 10.00-11.00 s (200 samples, 96.7 % complete).** Later packets keep correct timestamps, so the gap is only visible through the sequence/index - concatenating packets would silently shift every later pulse by 1.0 s (`fig4`).

**What each stream shows** (`fig1`, `fig2`, `fig3`, `fig4`; heart rate ~71 bpm, IBI 0.84 s):

| Stream | What / when | Time | Frequency |
|---|---|---|---|
| S1 | Clean pulses. Slow baseline movement (foot -0.29...+0.25), three taller beats (7.8, 21.0, 22.7 s). **End of record:** step of -0.19 at 29.69 s (1.9x the largest physiological slope, 0.10/sample), then **42 samples exactly constant (0.63487)**, then Nyquist-rate ringing in the last samples | one-off, last 0.3 s | no energy above ~20 Hz except the step |
| S2 | S1 + slow additive wander. Pulse gain is 1.00; shape unchanged | continuous | 98.6 % of the added energy < 1 Hz, components near 0.1-0.2 Hz and 0.5-0.6 Hz; wander/pulse power -8 to -10 dB per 10 s block vs -13 to -18 dB in S1 |
| S3 | Pulses visible but "fuzzy" | **stationary**: noise std per second constant, Gaussian (excess kurtosis 0.08) | band-limited noise ~22-50 Hz (sigma ~0.17) **plus a 60.000 Hz line** (amp 0.073); out-of-band SNR 7-11 dB |
| S4 | Regular ripple on every pulse | stationary, deterministic | lines at **exactly 20, 60 and 100 Hz** (amp 0.136 / 0.083 / >=0.142); amplitude CV < 0.5 %, phase drift < 0.01 rad over 30 s; 97.8 % of the > 12 Hz disturbance is a repeating 10-sample template |
| S5 | S1 content with **(i)** 1.0 s gap at 10.0-11.0 s, **(ii)** two frozen outputs at 18.50-18.60 s (20 samples) and 19.255-19.47 s (44 samples), both the **same constant 0.72097**, **(iii)** the same tail as S1 | three discrete events | hold and gap edges lift the PSD floor above 20 Hz by several orders of magnitude relative to S1 |

**Two recordings that differ meaningfully: S3 and S5.** S3 is an additive, stationary, spectral problem: every pulse is there, each measurement is noisy. S5 is a data-integrity problem: the signal is clean where it exists, and absent or replaced elsewhere.

**Competing explanations for one issue - S5 frozen output** (`q1a_frozen_output_evidence.csv`):

- *H1, digital hold / stale buffer (firmware or transport).* Predicts exact equality over the run, an interior value (not a rail), and possibly the same constant re-used.
- *H2, analog saturation or contact loss.* Predicts the output pinned at an ADC rail, or a noise floor, not an exact constant.
- *Data:* run std 1e-16 (exact), 44 % of full scale away from the nearest observed rail, and the **identical constant in two separate episodes**. This favors H1.
- *Smallest test that would change my mind:* the raw ADC codes and saturation/status flag for those two intervals. Codes at the rail with the flag set would mean H2.

**One unusual observation - S4's line at exactly 100 Hz (Nyquist), with 20/60/100 Hz = fs/10, 3fs/10, 5fs/10** (`q1a_tone_origin_evidence.csv`). S3's 60 Hz is also odd when the local mains is 50 Hz.

- *E1, a real electrical/optical source locked to the sampling clock* (LED multiplexing, ADC clock or switching-regulator coupling). Predicts a frequency stable to ppm and constant phase against the ADC - which is what I measure (59.9999-60.0000 Hz, phase flat).
- *E2, aliasing of a higher-frequency physical source sampled with no pre-filter* (LED PWM, lighting flicker). Predicts the same spectrum. After sampling an alias is identical to a real line.
- *Check that separates them:* re-acquire at another rate (e.g. 190 or 250 Hz). A real 60 Hz line stays at 60; an alias moves (a 140 Hz source would appear at 110 Hz at fs = 250). Also record with the LED off: if the line persists it is electrical, if it disappears it is optical.
- *Also noted:* the S1 tail (step + frozen) is **identical to S1 to 1e-6 in S5 and indistinguishable in S2**, so it sits in the shared waveform and points to end-of-record handling (firmware / storage), not one sensor.

**Measured downstream impact** (same 34 measurable pulses, errors vs S1; `q1a_downstream_impact_raw.csv`, tolerances: 10 ms, 10 %, 10 %, 10 %):

| | Counting | Peak timing median / max | Height | Area | Max slope | Other |
|---|---|---|---|---|---|---|
| S2 | 36 beats, OK | 1.2 / 2.3 ms | 2.2 % / 5 % | 5.9 % / 12 % | 1.4 % | **FWHM unstable**: 17 of 34 pulses off by > 20 ms |
| S3 | 36, OK | 11 / 51 ms | 36 % | 47 % | **456 %** | all 34 pulses outside tolerance |
| S4 | 36, OK | 12 / 32 ms | 30 % | 37 % | **344 %** | all 34 outside tolerance |
| S5 | **35: one beat lost in the gap** | 0 ms except 3 pulses (gap) and 1 destroyed | 0 % except 1 pulse | area affected on 4 pulses | 0 | **4 pulses unusable**: 10.29 s (in gap), 9.48 and 11.12 s (touch the gap), **19.33 s (pulse erased by the hold: height -42 %, FWHM unmeasurable)** |

Noise inflates derivative features most (max slope) because differentiation amplifies it. Peak timing and height suffer second. Counting survives because beat detection uses a 0.5-8 Hz band-pass. The same errors flow into HRV (IBI jitter), pulse transit time, AC/DC ratios used for SpO2 or perfusion index, and any ML features built from morphology.

**Decision (provisional, by 2 s window; `fig5`).** Principle: **Reject = information is destroyed** (gap, frozen output, step). **Review = information present but contaminated**, usable only after a verified mitigation, and the raw numbers must not be reported.

| | Pulse counting | Timing / area / morphology |
|---|---|---|
| S1 | Accept (last 2 s Review) | Accept; **last 2 s Reject** (step + frozen) |
| S2 | Accept | **Review** (wander overlaps the 0.5-2 Hz band); last 2 s Reject |
| S3 | Accept | **Review** (noise + 60 Hz line; recoverable, see Q1B) |
| S4 | Accept | **Review** (20/60/100 Hz lines; recoverable) |
| S5 | Accept except 10-12 s **Reject**, 18-20 s and 28-30 s Review | **Reject** 10-12, 18-20, 28-30 s (20 % of the record); the rest Accept |

---

## Q1B - One mitigation, tested and challenged

**Chosen:** S3. **Method:** zero-phase 4th-order Butterworth low-pass at 15 Hz (forward-backward, applied per contiguous segment). Reasoning: S3's noise starts ~22 Hz and 99.99 % of S1's pulse power is below ~10 Hz, so 15 Hz sits in the gap. A 60 Hz notch alone cannot work because the dominant problem is the 22-50 Hz band.

**Written before running** (`PREREG` in `q1b_mitigation.py`):
- *Should change:* power above 20 Hz falls >= 40 dB; noise-inflated descriptors (max slope, height) move toward the reference.
- *Must not change:* peak timing (median shift <= 5 ms), in-band 0.05-8 Hz power (< 0.1 dB), area (< 3 %).
- *Not working if:* the upstroke slope falls > 15 % below the reference, the height is biased > 3 %, the pulse-locked residual exceeds noise by > 5 sigma, or a pulse becomes unmeasurable.

**Same pulse (anchor 3.52 s), before / after / reference** (`fig6`, `q1b_S3_same_pulse.csv`):

| | Peak time (s) | Height | FWHM (ms) | Area | Max slope | Notch depth |
|---|---|---|---|---|---|---|
| raw | 3.5209 | 2.095 | 197.5 | 0.718 | 68.8 | 0.648 |
| filtered | 3.5166 | 1.560 | 229.3 | 0.535 | 14.4 | 0.533 |
| S1 reference | 3.5147 | 1.559 | 229.7 | 0.532 | 14.6 | 0.534 |

**All pulses, no exclusions** (34 measurable; `q1b_S3_method_comparison.csv`):

| | Pulses outside tolerance | Peak-time median / max | Height | Area | Max slope |
|---|---|---|---|---|---|
| raw | 34 | 11.2 / 51.4 ms | 35.7 % | 46.6 % | 456 % |
| **zero-phase LP15** | **2** | **3.0 / 5.3 ms** | **0.4 %** | **0.7 %** | **0.5 %** |
| causal LP15 | 34 | **29.6 ms (group delay)** | 0.9 % | 0.5 % | 7.5 % |
| Savitzky-Golay 21/3 | 34 | 4.6 / 18.5 ms | 2.7 % | 3.7 % | 31.7 % |
| zero-phase LP8 | 6 | 7.1 ms (over-smooths) | 1.3 % | 2.4 % | 1.1 % |
| zero-phase LP25 | 31 | 6.3 ms (noise leaks) | 3.7 % | 4.9 % | 28.5 % |
| notch 60 Hz only | 34 | 12.2 ms | 35.7 % | 41.8 % | 368 % |

The cut-off sweep (`fig9`) shows a U-shaped error with its minimum at 15 Hz: noise leaks above it, upstroke distortion appears below it.

**Verification beyond the reference** (`fig8`): in-band power change 0.0 dB; out-of-band power -49.9 dB (60 Hz line -121 dB); the pulse-locked mean of (raw - filtered) has max z = 2.8 over 35 pulses, so no systematic pulse shape was removed. All pre-registered criteria passed.

**What I could not make reliable, and why**
- **Absolute peak time is biased +3.0 ms** (signed median; also +2.9 ms on clean S1), although the filter has zero phase delay: smoothing an asymmetric peak moves its maximum later. **Time of maximum upstroke slope is unbiased (0.0 ms signed, 2.5 ms median error)**, so prefer it when absolute timing matters (e.g. pulse transit time).
- **FWHM is fragile.** The 2 remaining out-of-tolerance pulses (5.24 s and 6.07 s) fail only on FWHM, because the half-height level falls near the dicrotic notch and a 1-sample change flips the crossing. I treat FWHM as not reliably measurable on this waveform. Foot time / rise time has the same issue (a flat minimum: 171.6 vs 159.7 ms on the analysed pulse).
- **The method is signal-specific.** Applied to S4, plain LP15 leaves 6 pulses outside tolerance, because the 20 Hz tone sits just above the cut-off. Adding a zero-phase 20 Hz notch brings it to 2 (`fig*_S4_*`).
- **Zero-phase filtering is non-causal**, so it suits offline analysis. For streaming, use a linear-phase FIR and remove its known delay.

**Still uncertain:** the pseudo-reference is not independent, and this is one 30 s recording. **Check that would help most:** a simultaneous ECG or second PPG channel on the same finger, and a repeat recording with a different noise realization.

---

## Q1C - Spectrum and sampling thought experiment

**Sketch:** `outputs/fig10_q1c_sketch.png`. **Numerical check:** `fig11` (simulated at 4 kHz, sampled at 200 Hz with and without an anti-alias filter).

- **Where things appear** (fs = 200 Hz, observed 0-100 Hz): useful PPG 0-30 Hz (fundamental ~0.7-3 Hz); motion 0.5-2 Hz; the 10 Hz line, and if the source is non-sinusoidal its harmonics 20, 30, ... 100 Hz. Anything above 100 Hz folds back: `f_obs = |f - 200k|`, so harmonics 110...190 Hz land on 90...10 Hz (onto the same comb), a **190 Hz or 210 Hz source lands exactly at 10 Hz**, and a 137 Hz source lands at 63 Hz.
- **Overlap with useful signal:** motion (0.5-2 Hz) overlaps the pulse fundamental; the 10, 20 and 30 Hz lines sit inside the 0-30 Hz band; 40-100 Hz is outside it.
- **What a filter can remove:** a low-pass removes what is truly above the band (40-100 Hz harmonics, broadband noise); a gentle high-pass (0.05-0.3 Hz) removes baseline drift.
- **What a filter may damage:** a notch removes some real PPG energy at 10/20/30 Hz and rings if the line drifts; a low cut-off flattens the upstroke (my sweep: fc = 6 Hz gives ~8.6 % max-slope error); a high-pass near 0.5 Hz distorts diastolic shape.
- **What must instead be prevented or measured earlier:** *aliasing*. In the simulation the 190 Hz alias changed the 10 Hz line by -6 dB (anti-phase), and folded harmonics moved the 30-90 Hz lines by -4 to +5 dB, so amplitude **and** phase are corrupted and no later filter can undo it. Motion that overlaps the pulse band also needs an earlier measurement (accelerometer reference) or a Reject flag.
- **Filter priority:** (1) analog anti-alias / oversample + FIR decimation; (2) source mitigation (ambient rejection, synchronous demodulation, find the 10 Hz source); (3) zero-phase low-pass 15-30 Hz chosen from the data; (4) narrow notch at 10/20/30 Hz only if lines remain; (5) gentle high-pass 0.05-0.3 Hz; (6) accelerometer-referenced adaptive filter or quality gating. Table: `outputs/q1c_filter_priorities.csv`.

---

## Case 2 - Trace the fault through the system

**Observation A: S5 lost packets 20-21 and has frozen outputs with the same constant.**

- **(a) Fault locations:** *firmware / transport* (ring-buffer overrun, DMA or BLE retransmission drop; stale register re-sent) **vs** *ADC / analog front-end* (saturation, brown-out, or contact loss producing a pinned code).
- **(b) Evidence to request:** MCU-side packet counters and buffer-overrun flags; raw ADC codes and the saturation/status register around 10-11 s, 18.5 s and 19.26 s; BLE link statistics.
- **(c) Prevention / diagnostic:** firmware counters (produced / sent / dropped), a CRC and a "stale sample" flag in each packet. **Processing rule:** the per-pulse gate in `quality_gate.py` marks any pulse whose analysis span touches a gap, a frozen run (>= 5 samples) or a step as INVALID, and computes heart rate only from adjacent valid pulses.
- **(d) Verification** (`case2_fault_injection.py`, 20-30 trials per condition): the 1-3 packet gaps were found exactly in **100 %** of 60 trials and **no damaged pulse was called VALID**; 5-sample (25 ms) frozen runs were detected 100 % of the time with **0 damaged pulses called VALID**. The price is conservatism: about 1 collateral INVALID pulse per injected event. Clean data and clean+noise controls gave **0 false alarms**. On S5 the gate keeps 29 valid pulses and gives 71.0 bpm vs 71.4 bpm on S1.

**Observation B: S3/S4 narrow-band lines at 60 Hz (S3) and 20/60/100 Hz (S4), locked to the sample clock.**

- **(a) Fault locations:** *optical / analog* (LED driver or ambient flicker, regulator switching coupling) **vs** *ADC / sampling* (no anti-alias filter, so a higher-frequency source folds in; or digital clock coupling).
- **(b) Evidence to request:** a dark recording (LED off) and a no-finger recording; the same recording at fs = 190 and 250 Hz; an oscilloscope on the AFE output and LED drive; the supply rail spectrum.
- **(c) Prevention / diagnostic:** an analog anti-alias filter, or oversample at >= 1 kHz and decimate with an FIR; synchronous demodulation and ambient-light rejection. **Processing rule:** a line detector (+20 dB above the local floor at 20, 60, 100 Hz) forces REVIEW, and the raw number is never reported.
- **(d) Verification:** inject tones of 0.005-0.2 a.u. at 20/60/100 Hz. **QC flagged REVIEW at every amplitude tested, so no harmful case slipped through** (at 20 Hz it fired at 0.005 while damage only starts at 0.02; at 60 and 100 Hz harm already shows at 0.005 through max-slope error, the smallest amplitude tested, so I cannot claim an earlier margin there). *Note: this test exposed a real gap in my first version, which did not check 100 Hz; it is fixed and re-tested.* The same sweep with white noise showed an Accept threshold of 25 dB was too lax (max-slope error already 54 % at 28 dB), so it was raised to 35 dB, and derivative features need >= 45 dB or a mitigated signal.

**First three checks, in priority order:** (1) the firmware counter + raw ADC code/status dump for the S5 intervals (minutes, decides transport vs analog); (2) LED-off and different-fs recordings (decides optical vs alias vs clock coupling); (3) run the fault-injection regression (`case2_fault_injection.py`) in CI before any change ships.

**Recommendation to engineering (5 sentences).** The streams are one pulse train under different disturbances, and the pulse count is dependable in all five while timing, area and slope are not. S5 lost 1.0 s of packets and has two frozen outputs that look digital rather than analog, and one of them erased a whole pulse. S3 and S4 carry stationary lines locked to the sample clock; whether they are real or aliased is not yet known. Do not report timing, area, width or slope for S2-S5 from the raw stream, and never compute an interval across a gap or a frozen segment. The next experiment is an LED-off recording plus a different sampling rate, together with the raw ADC code and status dump for S5.

---

## Section 4 - Judgment situations

**A. Hiding the low-quality flag.** First I would ask what the demo is meant to show, then keep the flag but make it informative and calm (for example "signal quality: reviewing", with the reason on hover) and show the pulse count, which remains reliable. I would tell the team that a hidden flag turns a demo into a claim: if someone relies on a number we knew was not trustworthy, the cost is far higher than a less impressive screen, and the flag is also evidence of the quality gate working.

**B. A filter that "improves timing", but hard samples may have been removed.** I would re-run the comparison on every pulse that the reference can measure and report the exclusions (here 34 of 34 retained for the chosen method; 2 pulses fail tolerance on FWHM only, and the 2 edge pulses are unmeasurable for both raw and filtered), plus worst-case and signed errors, not only medians. If the mentor is right, I would narrow the claim to the subset actually measured, add the excluded pulses with their errors, and say that the filter improves timing only where the signal was already measurable.

---

## Tools and AI use (fill in and be honest)

*Draft to edit.* Tools: **Claude** generated the first version of the code and this text; Python (NumPy, SciPy, pandas, Matplotlib) ran the analysis. **What I checked independently:** *(fill in: e.g. re-ran every script, opened `outputs/*.csv`, hand-verified the S5 gap and the fold formula |f - 200k|, compared the same-pulse table against the plot).* **Claim I trust least:** the QC thresholds (35 dB SNR, -11 dB wander) because they are calibrated on one file plus synthetic injections, and the S1 pseudo-reference because it shares its pulse train with the other streams.
