import base64
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ASSIGNMENTS_DIR = Path(r"C:\ocean-ai\work\labs\day01\assignments")
INPUT_CSV = ASSIGNMENTS_DIR / "korea_sea_sst_2024_2026.csv"
HTML_PATH = ASSIGNMENTS_DIR / "sst_dashboard.html"
PLACEHOLDER = "/*__PRELOADED_SST_DATA__*/"


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    dates = sorted(df["time"].unique().tolist())

    cells_df = (
        df[["lat", "lon"]]
        .drop_duplicates()
        .sort_values(["lat", "lon"])
        .reset_index(drop=True)
    )
    cells = [[round(float(r.lat), 3), round(float(r.lon), 3)] for r in cells_df.itertuples(index=False)]

    cell_idx_map = {(c[0], c[1]): idx for idx, c in enumerate(cells)}
    date_idx_map = {d: idx for idx, d in enumerate(dates)}

    MISSING = -32768
    mat = np.full((len(dates), len(cells)), MISSING, dtype=np.int16)

    d_idx = df["time"].map(date_idx_map).to_numpy()
    c_idx = [cell_idx_map[(round(float(la), 3), round(float(lo), 3))] for la, lo in zip(df["lat"], df["lon"])]
    vals = np.rint(df["sst"].to_numpy(dtype=np.float64) * 100.0).astype(np.int16)
    mat[d_idx, c_idx] = vals

    daily = df.groupby("time")["sst"].agg(["mean", "min", "max"]).reindex(dates)
    payload = {
        "dates": dates,
        "cells": cells,
        "missing": MISSING,
        "scale": 100,
        "dailyMean": [None if pd.isna(v) else round(float(v), 2) for v in daily["mean"]],
        "dailyMin": [None if pd.isna(v) else round(float(v), 2) for v in daily["min"]],
        "dailyMax": [None if pd.isna(v) else round(float(v), 2) for v in daily["max"]],
        "valuesB64": base64.b64encode(mat.tobytes()).decode("ascii"),
    }

    js_line = "window.PRELOADED_SST_DATA = " + json.dumps(payload, separators=(",", ":")) + ";"
    html = HTML_PATH.read_text(encoding="utf-8")
    if PLACEHOLDER in html:
        new_html = html.replace(PLACEHOLDER, js_line, 1)
    elif re.search(r"window\.PRELOADED_SST_DATA\s*=\s*\{.*?\};", html):
        new_html = re.sub(r"window\.PRELOADED_SST_DATA\s*=\s*\{.*?\};", lambda _: js_line, html, count=1)
    else:
        raise RuntimeError(f"Data placeholder not found in {HTML_PATH}")

    HTML_PATH.write_text(new_html, encoding="utf-8")
    size_mb = HTML_PATH.stat().st_size / (1024 * 1024)
    print(f"Embedded data into {HTML_PATH} ({size_mb:.2f} MB) | dates={len(dates)}, cells={len(cells)}")


if __name__ == "__main__":
    main()
