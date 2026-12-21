from pathlib import Path
import pandas as pd
import xarray as xr

DATASETS_DIR = Path(r"C:\ocean-ai\datasets")
OUTPUT_CSV = Path(r"C:\ocean-ai\work\labs\day01\assignments\korea_sea_sst_2024_2026.csv")

LAT_SLICE = slice(32.5, 39.5)
LON_SLICE = slice(124.0, 131.0)


def main() -> None:
    nc_files = sorted(DATASETS_DIR.glob("sst.day.mean.*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No .nc files found in {DATASETS_DIR}")

    chunks = []
    for nc_path in nc_files:
        print(f"Reading {nc_path.name}...")
        with xr.open_dataset(nc_path) as ds:
            sub = ds["sst"].sel(lat=LAT_SLICE, lon=LON_SLICE)
            df_part = sub.to_dataframe().reset_index()
            df_part = df_part.dropna(subset=["sst"]).copy()
            df_part["time"] = pd.to_datetime(df_part["time"]).dt.strftime("%Y-%m-%d")
            df_part["lat"] = df_part["lat"].astype(float).round(3)
            df_part["lon"] = df_part["lon"].astype(float).round(3)
            df_part["sst"] = df_part["sst"].astype(float).round(2)
            chunks.append(df_part[["time", "lat", "lon", "sst"]])

    result = pd.concat(chunks, ignore_index=True)
    result = result.sort_values(["time", "lat", "lon"]).reset_index(drop=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_CSV, index=False)

    size_mb = OUTPUT_CSV.stat().st_size / (1024 * 1024)
    unique_cells = len(result[["lat", "lon"]].drop_duplicates())
    print(f"\nSaved: {OUTPUT_CSV} ({size_mb:.2f} MB)")
    print(f"Total rows: {len(result):,} | Unique ocean cells: {unique_cells:,}")
    print(f"SST range: {result['sst'].min():.2f} ~ {result['sst'].max():.2f} degC")


if __name__ == "__main__":
    main()
