"""학습된 모델, 점수, 예시 사진을 하나로 묶어 dashboard.html을 만든다. 예: python dashboard/build.py"""
import base64
import csv
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = HERE.parent
NAMES = {"sines": "사인파", "stripes": "줄무늬", "grid": "격자", "warped": "휘는 무늬", "bars": "띠무늬", "halftone": "인쇄 망점"}
# 깨끗한 시험 사진 150장(DIV2K 50 + Urban100 100) 중 40dB 이상으로 보존된 수
KEEP = [{"model": "v1", "count": 148, "total": 150}, {"model": "v2", "count": 140, "total": 150}]
EXAMPLES = [
    ("warped", "휘는 줄무늬 (합성)", "v2", "v1은 휘어 있는 줄무늬를 많이 남깁니다. v2로 바꿔 보세요.", "간격과 방향이 변하는 줄무늬까지 지웁니다. v1과 차이가 가장 큰 예입니다."),
    ("stripes", "일정한 줄무늬 (합성)", "v1", "간격이 일정한 줄무늬는 v1으로 충분합니다.", "v1과 결과가 거의 같습니다."),
    ("halftone", "인쇄 망점 (실제)", "v2", "망점은 줄지만 윤곽에 점 자국이 남습니다.", "망점에 가려진 풍경이 드러나고 윤곽의 점 자국도 v1보다 적습니다."),
    ("shutter", "조명 줄무늬 (실제)", "v2", "실제 줄무늬는 간격이 조금씩 변해 v1으로는 거의 지워지지 않습니다.", "줄무늬는 거의 사라지고 표면의 흠집은 남습니다."),
    ("chair", "모아레 (실패 예)", "v2", "카메라 모아레는 지우지 못합니다.", "모아레는 남고 원래 그물 무늬만 일부 흐려집니다. 이런 사진에는 맞지 않습니다."),
]


def weights(version):
    """1단계(MaskUNet) 가중치를 state_dict 순서 그대로 이어 붙인 16비트 실수."""
    state = torch.load(ROOT / "outputs" / version / "best.pt", map_location="cpu", weights_only=True)["model"]
    if any(k.startswith("first.") for k in state):
        state = {k: v for k, v in state.items() if k.startswith("first.")}
    flat = np.concatenate([v.float().numpy().ravel() for v in state.values()])
    return base64.b64encode(flat.astype("<f2").tobytes()).decode()


def scores():
    with open(ROOT / "outputs" / "v2" / "results.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "DIV2K" and r["noise"] in NAMES]
    return [{"name": name, **{r["method"]: float(r["psnr"]) for r in rows if r["noise"] == key}} for key, name in NAMES.items()]


def main():
    examples = [{"id": i, "title": t, "model": m, "note": {"v1": a, "v2": b},
                 "src": "data:image/jpeg;base64," + base64.b64encode((HERE / "examples" / f"{i}.jpg").read_bytes()).decode()}
                for i, t, m, a, b in EXAMPLES]
    data = {"weights": {v: weights(v) for v in ("v1", "v2")}, "scores": scores(), "keep": KEEP, "examples": examples}
    html = (HERE / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*ENGINE*/", (HERE / "engine.js").read_text(encoding="utf-8"))
    html = html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    out = ROOT / "dashboard.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    print(f"저장: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
