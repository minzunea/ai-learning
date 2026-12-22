"""원본 자료를 요약해 template.html에 삽입하고 polar_warming.html을 만든다."""
import base64
import csv
import gzip
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(r"C:\ocean-ai\datasets\global_warming")
PLACEHOLDER = "/*__POLAR_DATA__*/"
MAP_PLACEHOLDER = "/*__POLAR_MAP_JS__*/"
START = 1979 * 12  # 화면의 첫 달(1979년 1월). 달 번호는 연도*12 + (월-1)
CELL_KM = 25
TEMP_MISSING = -32768
NO_CELL = 65535
ICE_STEP = 2  # 해빙 농도 저장 간격(%)
# 지도로 보여 줄 반구. 투영 중심 경도, 원본 격자에서 극점의 (행, 열)
HEMI = {
    "N": {"lon0": -45.0, "pole": (234, 154)},
}


def read_tiff(path: Path) -> np.ndarray:
    """NSIDC의 비압축 16비트 단일 채널 TIFF를 읽는다(일부는 PIL이 열지 못함)."""
    b = path.read_bytes()
    e = "<" if b[:2] == b"II" else ">"
    off = struct.unpack(e + "I", b[4:8])[0]
    count = struct.unpack(e + "H", b[off:off + 2])[0]
    tags = {}
    for i in range(count):
        entry = b[off + 2 + 12 * i:off + 14 + 12 * i]
        tag, typ, n = struct.unpack(e + "HHI", entry[:8])
        if typ not in (3, 4):
            continue
        code, width = ("H", 2) if typ == 3 else ("I", 4)
        raw = entry[8:] if n * width <= 4 else b[struct.unpack(e + "I", entry[8:])[0]:]
        tags[tag] = struct.unpack(f"{e}{n}{code}", raw[:n * width])
    if tags[258] != (16,) or tags.get(259, (1,)) != (1,):
        raise ValueError(f"지원하지 않는 TIFF 형식: {path.name}")
    data = b"".join(b[o:o + n] for o, n in zip(tags[273], tags[279]))
    height, width = tags[257][0], tags[256][0]
    # 일부 파일은 마지막 묶음이 여분 행으로 채워져 있어 실제 크기만 쓴다.
    return np.frombuffer(data, dtype=e + "u2")[:height * width].reshape(height, width)


def ice_path(h: str, t: int) -> Path:
    return DATA_DIR / f"{h}_{t // 12}{t % 12 + 1:02d}_concentration_v4.0.tif"


def grid_latlon(h: str, shape):
    """극입체투영(Hughes 타원체, 표준위도 70도)의 각 칸 중심 위도·경도."""
    a, ecc = 6378.273, 0.081816153
    row0, col0 = HEMI[h]["pole"]
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    x = (x + 0.5 - col0) * CELL_KM
    y = (row0 - y - 0.5) * CELL_KM
    ts = np.deg2rad(70)
    t_of = lambda p: np.tan(np.pi / 4 - p / 2) / ((1 - ecc * np.sin(p)) / (1 + ecc * np.sin(p))) ** (ecc / 2)
    mc = np.cos(ts) / np.sqrt(1 - (ecc * np.sin(ts)) ** 2)
    t = np.hypot(x, y) * t_of(ts) / (a * mc)
    lat = np.pi / 2 - 2 * np.arctan(t)
    for _ in range(6):
        s = ecc * np.sin(lat)
        lat = np.pi / 2 - 2 * np.arctan(t * ((1 - s) / (1 + s)) ** (ecc / 2))
    lon = np.rad2deg(np.arctan2(x, -y)) + HEMI[h]["lon0"]
    return np.rad2deg(lat), lon % 360


def project(lon, lat):
    """경위도를 원본 격자의 (열, 행) 좌표로 바꾼다. grid_latlon의 역변환."""
    a, ecc = 6378.273, 0.081816153
    t_of = lambda p: np.tan(np.pi / 4 - p / 2) / ((1 - ecc * np.sin(p)) / (1 + ecc * np.sin(p))) ** (ecc / 2)
    ts = np.deg2rad(70)
    mc = np.cos(ts) / np.sqrt(1 - (ecc * np.sin(ts)) ** 2)
    rho = a * mc * t_of(np.deg2rad(lat)) / t_of(ts)
    ang = np.deg2rad(np.asarray(lon) - HEMI["N"]["lon0"])
    row0, col0 = HEMI["N"]["pole"]
    return col0 + rho * np.sin(ang) / CELL_KM, row0 + rho * np.cos(ang) / CELL_KM


def coastline(top: int, height: int, width: int) -> list:
    """지도에 걸치는 육지 윤곽. 각 항목은 [x0, y0, x1, y1, ...]이며 단위는 1/50칸."""
    data = json.loads((DATA_DIR / "ne_50m_land.geojson").read_text(encoding="utf-8"))
    rings = []
    for f in data["features"]:
        g = f["geometry"]
        for poly in [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]:
            for ring in poly:
                p = np.array(ring, float)
                if p[:, 1].max() < 25:
                    continue
                # 화면 밖 남쪽은 모양이 필요 없으므로 북위 10도에서 멈춘다.
                x, y = project(p[:, 0], np.maximum(p[:, 1], 10))
                y = y - top
                if x.max() < 0 or y.max() < 0 or x.min() > width or y.min() > height:
                    continue
                q = np.rint(np.column_stack([x, y]) * 50).astype(int)
                keep = np.r_[True, np.any(np.diff(q, axis=0) != 0, axis=1)]
                q, lon = q[keep], p[keep, 0]
                # 날짜변경선에서 자료가 나뉜 변은 해안선이 아니므로 따로 표시한다.
                seam = np.flatnonzero((np.abs(lon[:-1]) > 179.99) & (np.abs(lon[1:]) > 179.99)) + 1
                rings.append({"p": q.ravel().tolist(), "seam": seam.tolist()})
    return rings


def encode_ice(raw: np.ndarray) -> np.ndarray:
    """0~50은 농도/2(%), 251 극점 공백, 253 해안, 254 육지, 255 결측."""
    out = np.full(raw.shape, 255, np.uint8)
    ok = raw <= 1000
    out[ok] = np.rint(raw[ok] / (10 * ICE_STEP))
    for flag, code in ((2510, 251), (2530, 253), (2540, 254)):
        out[raw == flag] = code
    return out


def read_extent(h: str) -> dict:
    """달 번호별 공식 해빙 면적(백만 km²). 음수 채움값은 뺀다."""
    out = {}
    for m in range(1, 13):
        with (DATA_DIR / f"{h}_{m:02d}_extent_v4.0.csv").open() as f:
            rows = csv.reader(f)
            next(rows)
            out |= {int(r[0]) * 12 + m - 1: float(r[4]) for r in rows if float(r[4]) >= 0}
    return out


def read_co2(column: str) -> dict:
    with (DATA_DIR / "co2_mm_mlo.csv").open() as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {int(r["year"]) * 12 + int(r["month"]) - 1: float(r[column]) for r in rows if float(r[column]) > 0}


def open_temp(name: str) -> xr.Dataset:
    # time_bnds에는 해석할 수 없는 채움값이 있고 계산에 필요하지 않다.
    return xr.open_dataset(DATA_DIR / name, drop_variables="time_bnds")


def monthly_temp(name: str = "air.mon.anom.v6.1.nc") -> xr.DataArray:
    """1850~1900년 같은 달 평균 대비 월별 편차."""
    with open_temp(name) as ds:
        air = ds["air"].load()
    base = air.sel(time=slice("1850", "1900")).groupby("time.month").mean("time")
    return air.groupby("time.month") - base


def region_mean(t: xr.DataArray, lo: float, hi: float) -> xr.DataArray:
    part = t.where((t.lat >= lo) & (t.lat <= hi), drop=True)
    return part.weighted(np.cos(np.deg2rad(part.lat))).mean(("lat", "lon"))


def slope_per_decade(series: dict) -> float:
    """1979년부터의 월별 값에서 달마다의 평균(계절 변화)을 뺀 뒤 구한 10년당 기울기."""
    t = np.array([k for k in sorted(series) if k >= START])
    v = np.array([series[k] for k in t])
    # 달별 절편과 공통 기울기를 함께 맞춰 결측 달이 있어도 치우치지 않게 한다.
    design = np.column_stack([t / 120.0 - START / 120.0] + [(t % 12 == m).astype(float) for m in range(12)])
    return float(np.linalg.lstsq(design, v, rcond=None)[0][0])


def smooth(series: dict) -> dict:
    """직전 12개월 평균. 12개월이 모두 있는 달에만 계산한다."""
    out = {}
    for k in series:
        w = [series.get(k - i) for i in range(12)]
        if None not in w:
            out[k] = sum(w) / 12
    return out


def dense(series: dict, digits: int) -> dict:
    lo, hi = min(series), max(series)
    return {"start": lo, "v": [round(series[k], digits) if k in series else None for k in range(lo, hi + 1)]}


def pack(a: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(a.tobytes(), 9, mtime=0)).decode("ascii")


def load_ice(h: str, months) -> tuple[list, slice, np.ndarray]:
    """달별 원본 격자(없으면 None), 지도에 쓸 행 범위, 육지 마스크(바다는 0)."""
    def load(t):
        p = ice_path(h, t)
        return read_tiff(p) if p.exists() else None

    with ThreadPoolExecutor(4) as pool:
        raws = list(pool.map(load, months))
    # 한 번이라도 농도 15% 이상 얼음이 있던 행까지만 남겨, 겨울 얼음이 잘리지 않게 한다.
    seen = np.zeros(raws[0].shape, bool)
    for raw in raws:
        if raw is not None:
            seen |= (raw >= 150) & (raw <= 1000)
    rows = np.flatnonzero(seen.any(1))
    window = slice(max(0, rows[0] - 5), rows[-1] + 6)
    mask = encode_ice(raws[0])[window]
    return raws, window, np.where(mask < 253, 0, mask).astype(np.uint8)


def build_geo(h: str, window: slice, mask: np.ndarray, shape: tuple, lats: np.ndarray, lons: np.ndarray) -> dict:
    """지도 그리기에 필요한 투영, 해안선, 기온 격자 대응표."""
    lat, lon = (a[window] for a in grid_latlon(h, shape))
    row_of = np.cumsum(lats >= 60) - 1  # 위도 행 번호 -> 극지방만 남긴 행 번호
    # 각 지도 칸이 속하는 5도 기온 격자 번호
    outside = lat < 60
    i = np.abs(np.where(outside, 87.5, lat)[..., None] - lats).argmin(-1)
    j = np.abs((lon[..., None] - lons + 180) % 360 - 180).argmin(-1)
    index = (row_of[i] * len(lons) + j).astype("<u2")
    index[outside] = NO_CELL
    row0, col0 = HEMI[h]["pole"]
    return {
        "mask": pack(mask), "h": mask.shape[0], "w": mask.shape[1], "index": pack(index),
        "pole": [col0, row0 - int(window.start)],
        "r60": round(float(project(45.0, 60.0)[0] - col0), 3),  # 북위 60도 원의 반지름(칸)
        "land": coastline(int(window.start), *mask.shape),
    }


def pack_ice(h: str, months, raws: list, window: slice, mask: np.ndarray) -> str:
    """육지는 빼고 바다 칸만 달마다 저장한다."""
    sea = mask == 0
    layers = []
    for t, raw in zip(months, raws):
        if raw is None:
            layers.append(np.full(sea.sum(), 255, np.uint8))
            continue
        layer = encode_ice(raw)[window]
        if not np.array_equal(layer >= 253, ~sea):
            raise ValueError(f"육지 마스크가 다름: {ice_path(h, t).name}")
        layers.append(layer[sea])
    return pack(np.stack(layers))


def build_payload() -> dict:
    temp = monthly_temp()
    tkeys = (temp["time.year"] * 12 + temp["time.month"] - 1).values.astype(int)
    lats, lons = temp.lat.values, temp.lon.values
    regions = {"G": (-90, 90), "N": (60, 90)}
    temps = {k: dict(zip(tkeys.tolist(), region_mean(temp, *r).values.astype(float).tolist())) for k, r in regions.items()}
    extent = {h: read_extent(h) for h in HEMI}
    co2, co2_ds = read_co2("average"), read_co2("deseasonalized")
    end = max(max(s) for s in (*extent.values(), temps["G"], co2))
    months = range(START, end + 1)

    polar = lats >= 60
    hemi = {}
    for h in HEMI:
        raws, window, mask = load_ice(h, months)
        hemi[h] = build_geo(h, window, mask, raws[0].shape, lats, lons) | {"ice": pack_ice(h, months, raws, window, mask)}
    cells = temp.values[tkeys >= START][:, polar].reshape(int((tkeys >= START).sum()), -1)
    cells = np.where(np.isnan(cells), TEMP_MISSING, np.rint(np.nan_to_num(cells) * 10)).astype("<i2")
    return {
        "start": START, "end": end, "iceStep": ICE_STEP,
        "tempMissing": TEMP_MISSING, "noCell": NO_CELL, "nCells": cells.shape[1], "polarLats": lats[polar].tolist(), "lons": lons.tolist(), "cells": pack(cells), "hemi": hemi,
        "extent": {h: {"m": dense(s, 2), "s": dense(smooth(s), 3)} for h, s in extent.items()},
        "temp": {h: {"m": dense(s, 2), "s": dense(smooth(s), 3)} for h, s in temps.items()},
        "co2": {"m": dense(co2, 2), "s": dense(co2_ds, 2)},
        "slopes": {
            "extent": {h: round(slope_per_decade(s), 3) for h, s in extent.items()},
            "temp": {h: round(slope_per_decade(s), 3) for h, s in temps.items()},
            "co2": round(slope_per_decade(co2), 2),
        },
    }


def with_map_code(html: str) -> str:
    """두 화면이 함께 쓰는 지도 코드를 템플릿에 넣는다."""
    if html.count(MAP_PLACEHOLDER) != 1:
        raise RuntimeError("템플릿에 지도 코드 자리 표시가 하나 있어야 합니다.")
    return html.replace(MAP_PLACEHOLDER, (HERE / "polar_map.js").read_text(encoding="utf-8"))


def main() -> None:
    payload = build_payload()
    html = with_map_code((HERE / "template.html").read_text(encoding="utf-8"))
    if html.count(PLACEHOLDER) != 1:
        raise RuntimeError("template.html에 데이터 자리 표시가 하나 있어야 합니다.")
    line = "window.POLAR_DATA = " + json.dumps(payload, separators=(",", ":")) + ";"
    out = HERE / "polar_warming.html"
    out.write_text(html.replace(PLACEHOLDER, line), encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e6:.2f} MB)")
    print("10년당 변화:", payload["slopes"], "| 마지막 달:", f"{payload['end'] // 12}-{payload['end'] % 12 + 1:02d}")


if __name__ == "__main__":
    main()
