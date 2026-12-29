# day02 · 배열로 수온 격자 다루기

[전체 목록](../../README.md)

## 수업 노트북

[scratch.ipynb](scratch.ipynb)는 수업 중에 따라 쓴 실습 기록이다.

1. CSV 1,008행을 `(날짜 7, 위도 12, 경도 12)` 배열로 바꾸고 원하는 부분을 잘라 낸다.
2. 결측치를 빼고 평균을 구한다. 결측치까지 분모에 넣으면 평균이 틀린다.
3. 26°C 이상인 날을 반복문과 벡터 연산으로 각각 찾는다.
4. 같은 조건을 PyTorch 텐서로 옮겨 CPU와 GPU에서 실행한다.
5. 5년치 `.nc` 파일(1,827일)을 `xarray`로 열어 날짜와 위치로 값을 고른다.

| 자료 | 내용 |
|---|---|
| `busan_sst_grids.csv` | 7일치 수온 격자 |
| `busan_2020_2024.nc` | 2020~2024년 수온 격자 |

## 과제: 북극 온난화 지도와 예측

- **[polar_warming.html](assignments/polar_warming.html)**: 1979년부터의 해빙, 이산화탄소, 기온 변화를 월별로 재생한다. 지도는 해빙 농도와 기온 편차로 바꿔 볼 수 있다.
- **[forecast.html](assignments/forecast.html)**: 지금 추세가 이어질 때의 북극을 2050년까지 보여 준다.

### 예측값

| 항목 | 최근 관측 | 2040년 | 2050년 |
|---|---|---|---|
| 9월 북극 해빙 면적(백만 km²) | 4.81 (2026년) | 3.09 ± 2.45 | 2.37 ± 2.45 |
| 이산화탄소(ppm) | 427.3 (2025년) | 470.5 ± 8.7 | 503.7 ± 18.3 |
| 북위 60° 이북 기온 편차(°C) | 3.26 (2025년) | 4.50 ± 1.65 | 5.29 ± 1.67 |
| 전 지구 기온 편차(°C) | 1.29 (2025년) | 1.63 ± 0.39 | 1.87 ± 0.52 |

- 기온 편차는 1850~1900년 평균과의 차이다.
- 해빙과 기온은 최근 30년에 맞춘 직선, 이산화탄소는 전체 기간에 맞춘 2차 곡선이다.
- ± 값은 과거 시점의 자료만으로 그 뒤를 예측했을 때 나온 가장 큰 오차다.
- 과거 추세를 늘린 값이며 기후 모델의 예측이 아니다.

### 만드는 순서

| 순서 | 파일 | 역할 |
|---|---|---|
| 1 | [download_data.py](assignments/download_data.py) | 원본 자료를 `C:\ocean-ai\datasets\global_warming`에 내려받기 |
| 2 | [build_web_data.py](assignments/build_web_data.py) | `template.html`에 자료를 넣어 `polar_warming.html` 생성 |
| 3 | [build_forecast.py](assignments/build_forecast.py) | `forecast_template.html`에 추세를 넣어 `forecast.html` 생성 |

`polar_map.js`는 두 화면이 함께 쓰는 지도 코드다.

출처: NOAAGlobalTemp(NOAA PSL), NSIDC Sea Ice Index(G02135) Version 4, NOAA Global Monitoring Laboratory, Natural Earth
