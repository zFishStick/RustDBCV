import subprocess
import sys
from pathlib import Path


subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])

libraries = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("git+https://github.com/FelSiq/DBCV", "dbcv"),
]

for pip_name, import_name in libraries:
    try:
        __import__(import_name)
        print(f"{pip_name} is already installed.")
    except ImportError:
        print(f"{pip_name} not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])

ROOT = Path(__file__).resolve().parent
STEPS = ["generate_datasets.py", "run_dbscan.py", "dbcv_python.py"]

for step in STEPS:
    print(f"==> {step}")
    subprocess.run([sys.executable, str(ROOT / "src" / "python" / step)], check=True)