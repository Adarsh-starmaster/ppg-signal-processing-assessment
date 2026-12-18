"""Run the whole assessment pipeline and write every figure / table to ./outputs.
    python run_all.py
Total run time is roughly 30-60 s on a laptop."""
import contextlib
import io
import os
import time

import q1a_observe
import q1b_mitigation
import q1c_spectrum_sketch
import case2_fault_injection

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)


def run(name, fn, *a):
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*a)
    open(os.path.join(OUT, f"{name}_log.txt"), "w").write(buf.getvalue())
    print(f"{name:<28s} done in {time.time() - t0:5.1f} s -> outputs/{name}_log.txt")


if __name__ == "__main__":
    run("q1a", q1a_observe.main)
    run("q1b_S3", q1b_mitigation.main, "S3")
    run("q1b_S4_generalisation", q1b_mitigation.main, "S4")
    run("q1c", q1c_spectrum_sketch.main)
    run("case2_fault_injection", case2_fault_injection.main)
