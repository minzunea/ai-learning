# 나의 개발 기록

**수료할 때 보여 주고 싶은 일** 주제에 대한 학습된 모델과 대시보드

해양 자료를 읽고, 모델을 학습시키고, 브라우저에서 바로 열리는 화면으로 만든 과정을 날짜별로 모았다. 날짜를 누르면 자세한 설명이 나온다.

| 날짜 | 주제 | 과제 결과물 |
|---|---|---|
| [day01](labs/day01/README.md) | GPU 첫 계산, 수온이 25°C 이상인 날 찾기 | 한국 주변 바다 수온 대시보드 |
| [day02](labs/day02/README.md) | NumPy·PyTorch 배열로 수온 격자 다루기 | 북극 온난화 지도와 2050년까지의 추세 예측 |
| [day03](labs/day03/README.md) | 픽셀 세기로 CPU와 GPU 처리 시간 비교 | 수중 사진 보정 모델과 웹 페이지 |
| [day04](labs/day04/README.md) | 신경망 학습 원리와 어종 분류 | 분류기가 물고기를 보는지 배경을 보는지 검증 |
| [day05](labs/day05/README.md) | 고래 사진의 유사도, 고래 소리의 주파수 | 주기적 노이즈 제거 모델과 대시보드 |
| [day06](labs/day06/README.md) | 언어 모델의 토큰 생성과 KV 캐시 | 없음 |

## 바로 열어 볼 화면

내려받아 더블클릭하면 브라우저에서 열린다. 설치는 필요 없다.

- [한국 주변 바다 수온](labs/day01/assignments/sst_dashboard.html)
- [북극으로 보는 지구온난화](labs/day02/assignments/polar_warming.html) · [북극 예측](labs/day02/assignments/forecast.html)
- [수중 사진 보정](labs/day03/assginments/underwater_enhance.html)
- [주기적 노이즈 제거](labs/day05/assginments/dashboard.html)

## 폴더 구성

`labs/dayNN/`에는 수업 노트북과 입력 자료가, 그 안의 `assignments/`(day03~05는 `assginments/`)에는 과제가 있다.

용량이 큰 원본 자료와 학습된 모델 파일은 저장소에 없다. 다시 실행할 때 필요한 파일은 날짜별 README에 적었다.
