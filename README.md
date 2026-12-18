# MayaCardio PPG assessment - code

```
pip install -r requirements.txt
python run_all.py            # ~15 s: every figure + table lands in ./outputs
python build_notebook.py     # optional: rebuilds and executes ppg_assessment.ipynb
```

| File | Brief section | What it does |
|---|---|---|
| `ppg_lib.py` | all | Loader (packets -> fixed grid, gaps stay NaN), packet audit, flat-line / step detectors, segment-wise zero-phase filters, beat detection, per-pulse descriptors, window QC |
| `q1a_observe.py` | Q1A | Unmodified plots, PSD + spectrograms, S3 and S5 deep dives, hypothesis tests (frozen output, tone origin), QC decision map, measured downstream impact |
| `q1b_mitigation.py` | Q1B | Pre-registered expectations, method + alternatives, same-pulse comparison, all-pulse statistics, pulse-locked residual, cut-off sweep. `python q1b_mitigation.py S4` for the generalisation check |
| `q1c_spectrum_sketch.py` | Q1C | Labeled spectrum sketch, 4 kHz -> 200 Hz aliasing simulation, filter priority table |
| `quality_gate.py` | Case 2 | Per-pulse VALID / REVIEW / INVALID rule and gap-safe heart rate |
| `case2_fault_injection.py` | Case 2 | Injects known faults into clean S1 to measure recall, false alarms and threshold calibration |
| `ANSWERS_DRAFT.md` | all | Written answers, numbers taken from the logs |
| `ppg_assessment.ipynb` | all | Executed notebook: narrative + code + figures |

Output index: `fig1-5` Q1A, `fig6-9` Q1B (suffix `_S3` / `_S4`), `fig10-11` Q1C, `fig12` Case 2, `*_log.txt` printed results, `*.csv` every table.
