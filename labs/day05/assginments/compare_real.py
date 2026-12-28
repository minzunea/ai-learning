"""정답이 없는 실제 사진에 모델들을 적용해 나란히 저장한다: 원본 | 노치 필터 | 모델들
예: python compare_real.py outputs/v1/best.pt outputs/v2/best.pt -o outputs/v2/real_comparison.png
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from denoise import denoise
from model import load_model, notch_filter

SIZE = 480


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--photos", type=Path, default=Path(__file__).parent / "data" / "real")
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = [load_model(p, device) for p in args.models]
    rows = []
    for path in sorted(args.photos.glob("*.png")):
        a = np.array(Image.open(path).convert("RGB"))
        x = torch.from_numpy(a).permute(2, 0, 1)[None].float().to(device) / 255
        notch = (notch_filter(x)[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        shown = [a, notch] + [denoise(n, a, device) for n in nets]
        h, w = a.shape[:2]
        t, l = max(0, (h - SIZE) // 2), max(0, (w - SIZE) // 2)
        row = np.full((min(h, SIZE) + 4, len(shown) * (SIZE + 4), 3), 255, np.uint8)
        for j, image in enumerate(shown):
            c = image[t:t + SIZE, l:l + SIZE]
            row[:c.shape[0], j * (SIZE + 4):j * (SIZE + 4) + c.shape[1]] = c
        rows.append(row)
    Image.fromarray(np.concatenate(rows)).save(args.output)
    print(f"저장: {args.output}")


if __name__ == "__main__":
    main()
