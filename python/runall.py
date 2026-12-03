import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["generate_datasets.py", "run_dbscan.py", "dbcv_python.py"]

for step in STEPS:
    print(f"==> {step}")
    subprocess.run([sys.executable, str(ROOT / "src" / "python" / step)], check=True)