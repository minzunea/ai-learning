"""깨끗한 학습 사진에서 모델이 원래 무늬를 잘못 지우는 부분을 찾는다. 결과: outputs/hard.npz"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from model import load_model
from train import OUT, prepare, psnr

SIZE = 384


def tiles(job):
    k, path = job
    a = np.load(path)
    h, w = a.shape[:2]
    pos = [(k, t, l) for t in range(0, h - SIZE + 1, SIZE) for l in range(0, w - SIZE + 1, SIZE)]
    return pos, np.stack([a[t:t + SIZE, l:l + SIZE] for _, t, l in pos])


@torch.no_grad()
def main(model):
    net = load_model(model, "cuda")
    rows = []
    with ThreadPoolExecutor(3) as pool:
        files = prepare("train")
        for start in range(0, len(files), 24):      # 메모리를 아끼려고 24장씩 읽는다
            for pos, crops in pool.map(tiles, list(enumerate(files))[start:start + 24]):
                for i in range(0, len(crops), 8):
                    x = torch.from_numpy(crops[i:i + 8]).cuda().permute(0, 3, 1, 2).float() / 255
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        p, _ = net(x, chunk=128)
                    rows += [(*q, s) for q, s in zip(pos[i:i + 8], psnr(p.float().clamp(0, 1), x).tolist())]
    r = np.array(rows)
    print(f"조각 {len(r)}개, 40dB 미만 {(r[:, 3] < 40).sum()}개, 45dB 미만 {(r[:, 3] < 45).sum()}개, "
          f"40dB 미만이 있는 사진 {len(set(r[r[:, 3] < 40, 0]))}장")
    np.savez(OUT / "hard.npz", rows=r)


if __name__ == "__main__":
    main(sys.argv[1])
