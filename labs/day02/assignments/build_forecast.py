"""현재 추세를 2050년까지 늘려 forecast.html을 만든다. 보여 줄 연도는 화면에서 고른다."""
import json

import numpy as np

from build_web_data import (
    HERE, ICE_STEP, NO_CELL, START, build_geo, encode_ice, grid_latlon, load_ice,
    monthly_temp, pack, read_co2, read_extent, region_mean, with_map_code,
)

PLACEHOLDER = "/*__FORECAST_DATA__*/"
TARGET = 2050  # 고를 수 있는 마지막 해. template.html과 forecast_template.html의 max와 맞춘다.
EXAMPLE = 2040  # 터미널에 요약해 보여 줄 해
FIRST = 1979
BACKTEST_FROM = 1999  # 이 해부터 한 해씩 옮겨 가며, 그때까지의 자료만으로 앞날을 맞혀 본다.


def annual(series: dict) -> dict:
    """12개월이 모두 있는 해의 연평균."""
    out = {}
    for y in range(FIRST, TARGET):
        v = [series.get(y * 12 + m) for m in range(12)]
        if None not in v:
            out[y] = float(np.mean(v))
    return out


def trend(series: dict, end: int, window: int | None, degree: int):
    """end년까지의 자료(최근 window년)에 맞춘 추세 함수."""
    ys = np.array([y for y in sorted(series) if y <= end and (window is None or y > end - window)])
    return np.poly1d(np.polyfit(ys - end, [series[y] for y in ys], degree)), int(ys[0])


def backtest(series: dict, window: int | None, degree: int, horizon: int) -> list[float]:
    """과거 각 시점에서 horizon년 뒤를 예측했을 때의 오차(예측-실제)."""
    last = max(series)
    return [
        float(trend(series, e, window, degree)[0](horizon)) - series[e + horizon]
        for e in range(BACKTEST_FROM, last - horizon + 1)
        if e in series and e + horizon in series
    ]


def forecast(series: dict, window: int | None, degree: int) -> dict:
    last = max(series)
    f, start = trend(series, last, window, degree)
    half, widest = [], 0.0
    for h in range(1, TARGET - last + 1):
        widest = max(widest, max(abs(e) for e in backtest(series, window, degree, h)))
        half.append(round(widest, 3))
    return {
        "obs": {y: round(v, 3) for y, v in series.items()},
        "last": last,
        "fit": {y: round(float(f(y - last)), 3) for y in range(start, TARGET + 1)},
        "half": {last + h: v for h, v in enumerate(half, 1)},
    }


def line(years: np.ndarray, values: np.ndarray, at: int) -> tuple[np.ndarray, np.ndarray]:
    """열마다 직선을 맞춰 at년의 값과 1년당 기울기를 돌려준다. 자료가 없는 해는 뺀다."""
    ok = ~np.isnan(values).any(axis=1)
    x, v = years[ok] - years[ok].mean(), values[ok]
    slope = x @ v / (x @ x)
    return v.mean(axis=0) + slope * (at - years[ok].mean()), slope


def cell_area(shape: tuple) -> np.ndarray:
    """투영 왜곡을 고친 칸 넓이(백만 km²)."""
    lat, _ = grid_latlon("N", shape)
    scale = (1 + np.sin(np.deg2rad(70))) / (1 + np.sin(np.deg2rad(lat)))
    return 625 / scale**2 / 1e6


def concentration(raw: np.ndarray) -> np.ndarray:
    """농도(%). 극점의 관측 공백은 크기가 해마다 달라 가짜 추세를 만들므로 바로 둘레의 평균으로 채운다."""
    out = np.where(raw <= 1000, raw / 10, np.nan)
    hole = raw == 2510
    if hole.any():
        near = hole.copy()
        for _ in range(2):  # 공백에서 두 칸까지
            grown = near.copy()
            grown[1:] |= near[:-1]
            grown[:-1] |= near[1:]
            grown[:, 1:] |= near[:, :-1]
            grown[:, :-1] |= near[:, 1:]
            near = grown
        out[hole] = np.nanmean(out[near & ~hole])
    return out


def ice_maps(first_target: int) -> dict:
    """칸마다, 달마다 최근 30년 농도에 직선을 맞춘다. 지도 면적은 그 달의 면적 추세에 맞춘다."""
    end = max(read_extent("N"))
    ref = end // 12
    months = range(START, end + 1)
    raws, window, mask = load_ice("N", months)
    sea = mask == 0
    area = cell_area(raws[0].shape)[window][sea]
    years = np.arange(ref - 29, ref + 1, dtype=np.float32)
    base, slope, cuts, edges = [], [], [], []
    for m in range(12):
        v = np.full((len(years), sea.sum()), np.nan, np.float32)
        for n, y in enumerate(years.astype(int)):
            t = y * 12 + m - START
            if t < len(raws) and raws[t] is not None:
                v[n] = concentration(raws[t][window])[sea]
        a, b = line(years, v, ref)
        # 1바이트로 저장: 기준 연도 값은 1%, 기울기는 10년당 0.5% 단위
        a = np.clip(np.rint(a), -127, 127).astype(np.int8)
        b = np.clip(np.rint(b * 20), -127, 127).astype(np.int8)
        size = np.where(np.isnan(v).any(axis=1), np.nan, ((v >= 15) * area).sum(axis=1))
        area_ref, area_slope = line(years, size[:, None], ref)
        row = []
        for y in range(first_target, TARGET + 1):
            f = np.clip(a + b * ((y - ref) / 20), 0, 100)
            target = max(0.0, float(area_ref[0] + area_slope[0] * (y - ref)))
            order = np.argsort(-f, kind="stable")
            k = min(int(np.searchsorted(np.cumsum(area[order]), target)), len(order) - 1)
            row.append(round(float(np.clip(f[order[k]], 1, 99)), 1))  # 이 농도를 15%로 옮기면 면적이 맞는다.
        base.append(a), slope.append(b), cuts.append(row)
        last = next(t for t in range(len(raws) - 1, -1, -1) if t % 12 == m and raws[t] is not None and t < (ref * 12 - START))
        edges.append(encode_ice(raws[last])[window][sea])
    return {"mask": mask, "window": window, "shape": raws[0].shape, "ref": ref, "cuts": cuts,
            "base": pack(np.stack(base)), "slope": pack(np.stack(slope)), "edge": pack(np.stack(edges))}


def temp_maps(temp, last: int) -> dict:
    """5도 칸마다 달별 평균에 연평균 추세를 더한다. 달마다 따로 구한 추세보다 과거 검증 오차가 작았다."""
    polar = temp.where(temp.lat >= 60, drop=True).sel(time=slice(str(last - 29), str(last)))
    v = polar.values.reshape(30, 12, -1)
    years = np.arange(last - 29, last + 1, dtype=float)
    _, slope = line(years, v.mean(axis=1), last)
    base = v.mean(axis=0) + slope * (last - years.mean())
    return {"ref": last, "base": pack(np.rint(base * 100).astype("<i2")), "slope": pack(np.rint(slope * 1e4).astype("<i2")),
            "nCells": base.shape[1], "lats": polar.lat.values.tolist(), "lons": polar.lon.values.tolist()}


def main() -> None:
    temp = monthly_temp()
    keys = (temp["time.year"] * 12 + temp["time.month"] - 1).values.astype(int).tolist()
    region = lambda lo: annual(dict(zip(keys, region_mean(temp, lo, 90).values.astype(float).tolist())))
    extent = read_extent("N")
    series = {
        "ice": {y: extent[y * 12 + 8] for y in range(FIRST, TARGET) if y * 12 + 8 in extent},
        "co2": annual(read_co2("average")),
        "tempN": region(60),
        "tempG": region(-90),
    }
    methods = {"ice": (30, 1), "co2": (None, 2), "tempN": (30, 1), "tempG": (30, 1)}
    payload = {"target": TARGET, "first": FIRST, "min": max(max(s) for s in series.values()) + 1, "series": {k: forecast(s, *methods[k]) for k, s in series.items()}}

    # 달별 해빙 면적의 추세(지도 위에 적는 값)
    ice = ice_maps(payload["min"])
    ends = max(extent)
    monthly = []
    for m in range(12):
        s = {t // 12: v for t, v in extent.items() if t % 12 == m and t // 12 > ends // 12 - 30}
        ys = np.array(sorted(s), dtype=float)
        a, b = line(ys, np.array([[s[int(y)]] for y in ys]), ice["ref"])
        monthly.append([round(float(max(0, a[0] + b[0] * (y - ice["ref"]))), 2) for y in range(payload["min"], TARGET + 1)])
    geo = build_geo("N", ice.pop("window"), ice.pop("mask"), ice.pop("shape"), temp.lat.values, temp.lon.values)
    payload["map"] = {"geo": geo, "ice": ice, "temp": temp_maps(temp, max(series["tempN"])), "extent": monthly,
                      "iceStep": ICE_STEP, "noCell": NO_CELL}

    html = with_map_code((HERE / "forecast_template.html").read_text(encoding="utf-8"))
    if html.count(PLACEHOLDER) != 1:
        raise RuntimeError("forecast_template.html에 데이터 자리 표시가 하나 있어야 합니다.")
    out = HERE / "forecast.html"
    out.write_text(html.replace(PLACEHOLDER, "window.F = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";"), encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e3:.0f} KB)")
    for k, s in payload["series"].items():
        print(f"{k}: {s['last']}년 {s['obs'][s['last']]} -> {EXAMPLE}년 {s['fit'][EXAMPLE]} ±{s['half'][EXAMPLE]}")


if __name__ == "__main__":
    main()
