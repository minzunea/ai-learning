# day01 · 첫 GPU 계산과 수온 자료 읽기

[전체 목록](../../README.md)

## 수업 노트북

| 파일 | 내용 |
|---|---|
| [nb00_first_gpu.ipynb](nb00_first_gpu.ipynb) | 같은 덧셈과 비교를 CPU와 GPU에서 실행하고, 텐서가 놓인 장치를 확인한다. |
| [nb01_warm_days.ipynb](nb01_warm_days.ipynb) | 부산 남쪽 바다 한 칸(북위 34.625°, 동경 129.125°)의 일주일 수온에서 기준 이상인 날을 골라 그래프와 지도로 확인한다. |

2024년 7월 21~27일 자료에서 기준에 따라 남는 날짜는 다음과 같다.

| 기준 | 해당 날짜 |
|---|---|
| 25°C 이상 | 7월 24, 25, 26, 27일 |
| 26°C 이상 | 7월 26, 27일 |

노트북은 출력을 지운 상태로 저장했으므로 결과를 보려면 다시 실행한다.

## 과제: 한국 주변 바다 수온 대시보드

[sst_dashboard.html](assignments/sst_dashboard.html)을 열면 날짜별 수온 지도와 전체 기간의 수온 변화를 볼 수 있다. 날짜를 옮기거나 재생할 수 있고, 지도와 그래프를 저장할 수 있다.

- **범위**: 북위 32.5~39.5°, 동경 124~131°의 바다 542칸
- **기간**: 2024년 1월 1일 ~ 2026년 12월 19일, 1,084일
- **수온**: -1.8 ~ 31.56°C

| 파일 | 역할 |
|---|---|
| [extract_korea_sst.py](assignments/extract_korea_sst.py) | NOAA 원본(`.nc`)에서 한국 주변 바다만 잘라 CSV로 저장 |
| `korea_sea_sst_2024_2026.csv` | 잘라 낸 결과, 587,528행 |
| [build_web_data.py](assignments/build_web_data.py) | CSV를 압축해 대시보드 HTML에 삽입 |

CSV부터 다시 만들려면 `C:\ocean-ai\datasets`에 `sst.day.mean.*.nc` 파일이 있어야 한다.

## 자료

| 파일 | 내용 |
|---|---|
| `busan_sst_week.csv` | 한 칸의 일주일 수온 |
| `busan_sst_20240724.csv` | 2024년 7월 24일의 수온 격자 |

출처: [NOAA OISST](https://www.ncei.noaa.gov/products/optimum-interpolation-sst)
