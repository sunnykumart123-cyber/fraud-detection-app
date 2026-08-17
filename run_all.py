"""
run_all.py
----------
One command to build the whole project:
    make_data -> eda -> train

Usage:
    python run_all.py
Env:
    FORCE_SYNTHETIC=1  -> skip download, always synthesize data.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")


def run(script):
    print(f"\n{'='*60}\n[run_all] {script}\n{'='*60}")
    r = subprocess.run([sys.executable, os.path.join(SRC, script)], cwd=SRC)
    if r.returncode != 0:
        print(f"[run_all] {script} FAILED (exit {r.returncode})")
        sys.exit(r.returncode)


def main():
    run("make_data.py")
    run("eda.py")
    run("train.py")
    run("leakage_check.py")
    print("\n[run_all] DONE. See reports/metrics.json and reports/*.png")
    print("[run_all] Launch the app with:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
