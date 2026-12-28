"""시험 사진에서 입력 / 고전 노치 필터 / 학습 모델들을 비교한다. 결과: --out 폴더의 results.csv, comparison.png
예: python evaluate.py --out outputs/v2 --models v1=outputs/v1/best.pt v2=outputs/v2/best.pt

노치 필터의 설정은 검증 사진(DIV2K valid 앞 50장)에서 고르고,
점수는 학습과 설정 선택에 쓰지 않은 사진(뒤 50장, Urban100)에서만 잰다.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import save_image

from denoise import denoise
from model import load_model, notch_filter
from noise import KINDS, REAL_KINDS, degrade, degrade_real
from train import DATA, OUT, prepare, psnr

SIZE = 768      # PSNR 평균은 60dB(차이가 보이지 않는 수준)에서 잘라 계산한다


def ssim(p, y, size=11, sigma=1.5):
    t = torch.arange(size, device=p.device, dtype=p.dtype) - size // 2
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    kernel = (k[:, None] * k[None, :]).expand(3, 1, size, size)
    blur = lambda v: F.conv2d(v, kernel, groups=3)
    mp, my = blur(p), blur(y)
    vp, vy, cov = blur(p * p) - mp ** 2, blur(y * y) - my ** 2, blur(p * y) - mp * my
    s = (2 * mp * my + 1e-4) * (2 * cov + 9e-4) / ((mp ** 2 + my ** 2 + 1e-4) * (vp + vy + 9e-4))
    return s.mean().item()


def center(path):
    if path.suffix == ".npy":
        a = np.load(path, mmap_mode="r")
    else:
        with Image.open(path) as im:
            a = np.asarray(im.convert("RGB"))
    h, w = a.shape[:2]
    top, left = max(0, (h - SIZE) // 2), max(0, (w - SIZE) // 2)
    return torch.from_numpy(a[top:top + SIZE, left:left + SIZE].copy()).permute(2, 0, 1).float() / 255


def noisy_version(clean, i, kind):
    """(노이즈 사진, 정답)"""
    g = torch.Generator().manual_seed(90_000 + i)
    return degrade_real(clean, g, kind) if kind in REAL_KINDS else (degrade(clean, g, kind), clean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[f"model={OUT / 'v1' / 'best.pt'}"], help="이름=경로")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {name: load_model(path, device) for name, path in (m.split("=", 1) for m in args.models)}
    valid = prepare("valid")
    val, test = valid[:50], valid[50:]
    urban = sorted((DATA / "Urban100_HR").glob("*.png"))

    # 1) 노치 필터 설정 고르기(검증 사진)
    pairs = [noisy_version(c, 1000 + i, (KINDS + REAL_KINDS)[i % 6]) for i, c in enumerate(map(center, val[:24]))]
    scores = {}
    for th in (1.0, 1.5, 2.0, 2.5):
        for r in (3, 5, 10):
            scores[th, r] = np.mean([psnr(notch_filter(x[None].to(device), th, r).clamp(0, 1), y[None].to(device)).item()
                                     for x, y in pairs])
    th, r = max(scores, key=scores.get)
    print(f"노치 필터 설정: threshold={th}, radius={r} (검증 {scores[th, r]:.2f} dB)")

    def run_model(net, x):
        out = denoise(net, (x[0] * 255).round().byte().permute(1, 2, 0).cpu().numpy(), device)
        return torch.from_numpy(out).permute(2, 0, 1)[None].float().to(device) / 255
    methods = {"input": lambda x: x,
               "notch": lambda x: notch_filter(x, th, r).clamp(0, 1),
               **{name: (lambda x, net=net: run_model(net, x)) for name, net in nets.items()}}

    # 2) 시험
    sets = [("DIV2K", kind, test) for kind in KINDS + REAL_KINDS] + [("DIV2K", "clean", test)]
    if urban:
        sets += [("Urban100", "mixed", urban), ("Urban100", "clean", urban)]
    else:
        print("Urban100이 없어 반복 무늬 시험은 건너뜁니다.")
    table = []
    for name, kind, files in sets:
        got = {m: [] for m in methods}
        for i, f in enumerate(files):
            y = center(f)
            x, y = (y, y) if kind == "clean" else noisy_version(y, i, None if kind == "mixed" else kind)
            x, y = x[None].to(device), y[None].to(device)
            for m, fn in methods.items():
                p = fn(x)
                got[m].append((psnr(p, y).item(), ssim(p, y)))
        base = np.array(got["input"])[:, 0]
        for m, v in got.items():
            v = np.array(v)
            worse = int((v[:, 0] < base).sum())
            table.append([name, kind, m, len(files), np.minimum(v[:, 0], 60).mean().round(3), v[:, 1].mean().round(4), round(v[:, 0].min(), 2), worse])
            print(f"{name:<9}{kind:<8}{m:<6} PSNR {np.minimum(v[:, 0], 60).mean():6.2f} (최저 {v[:, 0].min():5.2f})  "
                  f"SSIM {v[:, 1].mean():.4f}  입력보다 나빠진 사진 {worse}/{len(files)}", flush=True)
    with open(args.out / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "noise", "method", "images", "psnr", "ssim", "min_psnr", "worse_than_input"])
        w.writerows(table)

    # 3) 눈으로 볼 비교 그림: 정답 | 입력 | 노치 | 모델들
    rows = []
    for i, kind in enumerate(KINDS + REAL_KINDS):
        x, y = noisy_version(center(test[i])[:, :512, :512], i, kind)
        rows += [y] + [fn(x[None].to(device))[0].cpu() for fn in methods.values()]
    save_image(rows, args.out / "comparison.png", nrow=len(methods) + 1)


if __name__ == "__main__":
    main()
