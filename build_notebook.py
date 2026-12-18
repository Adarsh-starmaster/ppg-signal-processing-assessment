"""Build and execute ppg_assessment.ipynb from ANSWERS_DRAFT.md + the analysis modules.
    python build_notebook.py
The notebook narrative is taken from ANSWERS_DRAFT.md so the text and the code never drift apart."""
import os
import re

import nbformat as nbf
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
md = open(os.path.join(HERE, "ANSWERS_DRAFT.md"), encoding="utf-8").read()

# split on level-2 headings, keep heading text
parts = re.split(r"\n(?=## )", md)
head, secs = parts[0], parts[1:]
sec = {re.match(r"## (.*)", s).group(1).split(" - ")[0].split(" ")[0]: s for s in secs}


def get(prefix):
    for s in secs:
        if s.startswith("## " + prefix):
            return s
    raise KeyError(prefix)


def show(*names):
    lines = ["from IPython.display import Image, display"]
    for n in names:
        lines.append(f"display(Image(filename='outputs/{n}', width=950))")
    return "\n".join(lines)


nb = nbf.v4.new_notebook()
C = nb.cells
C.append(nbf.v4.new_markdown_cell(head))
C.append(nbf.v4.new_code_cell(
    "import warnings; warnings.filterwarnings('ignore')\n"
    "import pandas as pd; pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)\n"
    "import ppg_lib as L, q1a_observe as A, q1b_mitigation as B, q1c_spectrum_sketch as Cq\n"
    "import case2_fault_injection as F, quality_gate as G\n"
    "recs = L.load_recordings('candidate_ppg_packets.json')   # packets -> fixed 6000-sample grid; gaps stay NaN"))

C.append(nbf.v4.new_markdown_cell(get("Declared")))
C.append(nbf.v4.new_markdown_cell(get("Q1A")))
C.append(nbf.v4.new_code_cell("_ = A.main()"))
C.append(nbf.v4.new_code_cell(show("fig1_all_streams_unmodified.png", "fig2_psd_and_spectrograms.png",
                                   "fig3_deep_dive_S3.png", "fig4_deep_dive_S5.png", "fig5_qc_decision_map.png")))

C.append(nbf.v4.new_markdown_cell(get("Q1B")))
C.append(nbf.v4.new_code_cell("tab, checks = B.main('S3')"))
C.append(nbf.v4.new_code_cell(show("fig6_S3_before_after.png", "fig7_S3_feature_errors.png",
                                   "fig8_S3_pulse_locked_residual.png", "fig9_S3_cutoff_sweep_and_response.png")))
C.append(nbf.v4.new_markdown_cell("*Generalisation check: the same pipeline on S4 (tones, not broadband noise).*"))
C.append(nbf.v4.new_code_cell("_ = B.main('S4')"))

C.append(nbf.v4.new_markdown_cell(get("Q1C")))
C.append(nbf.v4.new_code_cell("Cq.main()"))
C.append(nbf.v4.new_code_cell(show("fig10_q1c_sketch.png", "fig11_q1c_simulation.png")))

C.append(nbf.v4.new_markdown_cell(get("Case 2")))
C.append(nbf.v4.new_code_cell(
    "# the safe-failure rule on the real streams\n"
    "for k, r in recs.items():\n"
    "    g = G.pulse_gate(r)\n"
    "    print(k, g.status.value_counts().to_dict(), G.gated_heart_rate(g))\n"
    "G.pulse_gate(recs['S5']).query(\"status != 'VALID'\")"))
C.append(nbf.v4.new_code_cell("_ = F.main()"))
C.append(nbf.v4.new_code_cell(show("fig12_fault_injection_summary.png")))

C.append(nbf.v4.new_markdown_cell(get("Section 4")))
C.append(nbf.v4.new_markdown_cell(get("Tools")))

nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
os.chdir(HERE)
NotebookClient(nb, timeout=600, kernel_name="python3").execute()
nbf.write(nb, os.path.join(HERE, "ppg_assessment.ipynb"))
print("wrote ppg_assessment.ipynb")
