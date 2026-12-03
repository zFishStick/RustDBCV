from datetime import date
import time
from pathlib import Path

import pandas as pd
from sklearn import cluster
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "synthetic"
OUT_DIR = ROOT / "results" / f"{date.today().isoformat()}_dbscan_synthetic"
OUT_DIR.mkdir(parents=True, exist_ok=True)

default_base = {"eps": 0.3}
datasets_list = [
    ("noisy_circles", {}),
    ("noisy_moons", {}),
    ("varied", {"eps": 0.18}),
    ("aniso", {"eps": 0.15}),
    ("blobs", {}),
    ("no_structure", {}),
]

timings = []

for name, algo_params in datasets_list:
    params = default_base.copy()
    params.update(algo_params)

    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    coord_cols = [c for c in df.columns if c.startswith("x")]
    X = df[coord_cols].to_numpy()

    X = StandardScaler().fit_transform(X)

    dbscan = cluster.DBSCAN(eps=params["eps"])

    t0 = time.time()
    dbscan.fit(X)
    t1 = time.time()

    y_pred = dbscan.labels_.astype(int)

    out = pd.DataFrame(X, columns=coord_cols)
    out["label"] = y_pred
    out.to_csv(OUT_DIR / f"{name}_dbscan.csv", index=False)

    n_clusters = len(set(y_pred) - {-1})
    n_noise = int((y_pred == -1).sum())
    print(f"{name:14s} eps={params['eps']:<5} cluster={n_clusters} noise={n_noise} time={t1 - t0:.4f}s")
    timings.append({"dataset": name, "eps": params["eps"], "seconds": t1 - t0})

pd.DataFrame(timings).to_csv(OUT_DIR / "dbscan_timings.csv", index=False)
