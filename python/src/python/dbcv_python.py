import sys
from datetime import date
from pathlib import Path

import dbcv
import pandas as pd
import numpy as np
import scipy.stats


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"


def latest_dbscan_dir() -> Path:
    dirs = sorted(RESULTS_DIR.glob("*_dbscan_synthetic"))
    if not dirs:
        raise FileNotFoundError("Nessuna cartella *_dbscan_synthetic in results/")
    return dirs[-1]


def main():
    in_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_dbscan_dir()
    out_dir = RESULTS_DIR / f"{date.today().isoformat()}_dbcv_python"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    # for path in sorted(in_dir.glob("*_dbscan.csv")):
    #     name = path.name.removesuffix("_dbscan.csv")
    #     df = pd.read_csv(path)
    #     X = df.drop(columns="label").to_numpy()
    #     y_pred = df["label"].to_numpy().astype(int)

    #     score = dbcv.dbcv(X, y_pred)
    #     print(f"{name:14s} DBCV = {score:.12f}")
    #     rows.append({"dataset": name, "dbcv": score})

    # pd.DataFrame(rows).to_csv(out_dir / "dbcv_python.csv", index=False)
    # (out_dir / "input.txt").write_text(in_dir.name)

    pd.DataFrame(rows).to_csv(out_dir / "dbcv_python.csv", index=False)
    (out_dir / "input.txt").write_text(in_dir.name)

    # DEBUG: calcolo DBCV per noisy_moons_dbscan.csv
    debug_path = in_dir / "noisy_moons_dbscan.csv"
    if debug_path.exists():
        df = pd.read_csv(debug_path)
        X = df.drop(columns="label").to_numpy()
        y_pred = df["label"].to_numpy().astype(int)


        _orig_rankdata = scipy.stats.rankdata

        def _rankdata_int(*args, **kwargs):
            return np.asarray(_orig_rankdata(*args, **kwargs)).astype(int)

        scipy.stats.rankdata = _rankdata_int

        score = dbcv.dbcv(X, y_pred)
        print(f"DEBUG: {debug_path.name} DBCV = {score:.12f}")


if __name__ == "__main__":
    main()