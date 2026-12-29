# day03 · 픽셀 세기와 GPU 처리 시간

[전체 목록](../../README.md)

## 수업 노트북

수중 사진 48장의 정답 그림에서 어류·척추동물 픽셀을 세고, 같은 계산에 걸리는 시간을 장치별로 쟀다. 두 노트북은 실행한 컴퓨터가 다르다.

| 파일 | 실행 장치 |
|---|---|
| [nb01_day03_pc.ipynb](nb01_day03_pc.ipynb) | 내 PC, GeForce RTX 5060 |
| [nb01_day03_server.ipynb](nb01_day03_server.ipynb) | 학교 서버, RTX 6000 Ada |

### 48장을 한 번 처리한 시간

10회 중앙값(ms)이다. 왕복은 GPU로 보내고 결과를 돌려받는 시간까지 포함한다.

| 장치 | CPU | GPU | 왕복 |
|---|---|---|---|
| 내 PC | 4.58 | 0.41 | 1.42 |
| 서버 | 15.53 | 2.39 | 2.32 |

### 48장을 32,768회 반복한 시간

| 내 CPU | 내 GPU | 서버 GPU |
|---|---|---|
| 141.5초 | 13.8초 | 4.5초 |

한 번만 처리할 때는 내 PC의 GPU가 서버보다 빨랐지만, 오래 반복하는 작업에서는 서버 GPU가 약 3배 빨랐다. 다른 작업이 함께 돌고 있었는지는 기록하지 않았다.

`timing_*.csv`는 처리 시간, `counts_*.csv`는 사진별 픽셀 수다. 두 장치의 픽셀 수는 모두 같다.

### 다시 실행하려면

`SUIM.zip`(약 166MB)은 저장소에 없다. [SUIM 미러](https://huggingface.co/datasets/SatwikKambham/suim)에서 받아 노트북과 같은 폴더에 압축된 채로 둔다. 파일이 없으면 모의 자료로 실행된다.

## 과제: 수중 사진 보정

[underwater_enhance.html](assginments/underwater_enhance.html)에 사진을 넣으면 푸른 색감을 줄인 결과를 보여 준다. 계산은 브라우저 안에서 하며 사진은 전송되지 않는다. 사진이 없으면 예시 사진 버튼 4개로 바로 시험해 볼 수 있다. 예시 사진의 출처는 [sources.txt](assginments/examples/sources.txt)에 있다.

[underwater_enhance.ipynb](assginments/underwater_enhance.ipynb)에서 네 방법을 비교했다. 학습에 쓰지 않은 시험 사진 89장의 평균이며, 두 점수 모두 높을수록 기준 사진에 가깝다.

| 방법 | PSNR(dB) | SSIM |
|---|---|---|
| 원본 | 17.17 | 0.767 |
| 주파수 보정(학습 없음) | 16.73 | 0.807 |
| U-Net | 20.31 | 0.883 |
| **U-Net + 주파수 손실** | **20.59** | **0.887** |

- 웹 페이지에는 점수가 가장 높은 U-Net + 주파수 손실 모델을 넣었다.
- 기준 사진은 여러 보정 결과 중 사람이 고른 것이라 물속의 실제 색은 아니다.
- 점수는 [results.csv](assginments/results.csv)에 있다.
- [comparison.png](assginments/comparison.png)는 예시 사진 네 장에 네 방법을 적용한 그림이다. 기준 사진이 없어 점수에는 들어가지 않는다.

자료: [UIEB](https://li-chongyi.github.io/proj_benchmark) 890쌍(Li et al., IEEE TIP 2019). 비상업적 학습 목적으로 썼으며 저장소에는 없다. 다시 학습하려면 따로 받아 노트북의 `RAW`, `REF` 경로를 고친다.
