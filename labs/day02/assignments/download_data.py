"""북극 온난화 사이트의 원본 자료를 내려받는다.

달마다 값이 늘어나는 파일(기온, 이산화탄소, 해빙 면적)은 서버에서 바뀌었을 때만 다시 받는다.
월별 해빙 지도와 해안선은 이미 있으면 건너뛴다.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from email.utils import formatdate, parsedate_to_datetime
from pathlib import Path
import os
import urllib.error
import urllib.request

DATA_DIR = Path(r"C:\ocean-ai\datasets\global_warming")
PSL = "https://psl.noaa.gov/thredds/fileServer/Datasets/noaaglobaltemp/"
NSIDC = "https://noaadata.apps.nsidc.org/NOAA/G02135/"
GML = "https://gml.noaa.gov/webdata/ccgg/trends/co2/"
COAST = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
YEARS = range(1979, date.today().year + 1)
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def targets():
    yield PSL + "v6.1/air.mon.anom.v6.1.nc"
    yield GML + "co2_mm_mlo.csv"
    yield COAST + "ne_50m_land.geojson"
    for m, name in enumerate(MONTHS, 1):
        yield NSIDC + f"north/monthly/data/N_{m:02d}_extent_v4.0.csv"
        for y in YEARS:
            yield NSIDC + f"north/monthly/geotiff/{m:02d}_{name}/N_{y}{m:02d}_concentration_v4.0.tif"


def valid(name: str, head: bytes) -> bool:
    if name.endswith(".tif"):
        return head[:4] in (b"II*\x00", b"MM\x00*")
    if name.endswith(".nc"):
        return head[:4] == b"\x89HDF" or head[:3] == b"CDF"
    return not head.lstrip().startswith(b"<")


def unchanged(path: Path, size: str | None, modified: str | None) -> bool:
    """조건부 요청을 무시하는 서버를 위해 수정 시각으로, 없으면 크기로 판단한다."""
    old = path.stat()
    if modified:
        return parsedate_to_datetime(modified).timestamp() <= old.st_mtime
    return size == str(old.st_size)


def fetch(url: str):
    name = url.rsplit("/", 1)[1]
    path = DATA_DIR / name
    request = urllib.request.Request(url)
    if path.exists():
        if name.endswith((".tif", ".geojson")):
            return name, "있음"
        request.add_header("If-Modified-Since", formatdate(path.stat().st_mtime, usegmt=True))
    part = path.with_name(name + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                expected = r.headers.get("Content-Length")
                modified = r.headers.get("Last-Modified")
                if path.exists() and unchanged(path, expected, modified):
                    return name, "있음"
                with part.open("wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
            size = part.stat().st_size
            with part.open("rb") as f:
                head = f.read(16)
            if (expected and size != int(expected)) or not valid(name, head):
                raise OSError(f"파일 검사 실패 ({size} bytes)")
            updated = path.exists()
            if modified:  # 다음 실행에서 바뀌었는지 물어볼 수 있게 서버의 수정 시각을 남긴다.
                stamp = parsedate_to_datetime(modified).timestamp()
                os.utime(part, (stamp, stamp))
            part.replace(path)
            return name, "갱신" if updated else "받음"
        except urllib.error.HTTPError as e:
            if e.code == 304:
                return name, "있음"
            if e.code == 404:
                return name, "없음"
            error = e
        except OSError as e:
            error = e
    return name, f"실패: {error}"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(fetch, targets()))
    for name, status in results:
        if status != "있음":
            print(name, status)
    ok = sum(s in ("있음", "받음", "갱신") for _, s in results)
    size = sum(p.stat().st_size for p in DATA_DIR.iterdir()) / 1e6
    print(f"준비된 파일 {ok}/{len(results)}개, {size:.0f} MB: {DATA_DIR}")
    if any(s.startswith("실패") for _, s in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
