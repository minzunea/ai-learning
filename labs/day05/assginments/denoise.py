"""사진 한 장의 주기적 노이즈를 제거한다. 예: python denoise.py 입력.jpg -o 출력.png"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from model import load_model


@torch.no_grad()
def denoise(net, array, device):
    """(H, W, 3) uint8 -> 같은 크기의 uint8"""
    x = torch.from_numpy(array.copy()).permute(2, 0, 1)[None].float().to(device) / 255
    with torch.autocast(device, dtype=torch.bfloat16):
        p, _ = net(x)
    return (p[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="기본값: 입력이름_denoised.png")
    ap.add_argument("--model", type=Path, default=Path(__file__).parent / "outputs" / "v1" / "best.pt")
    ap.add_argument("--compare", action="store_true", help="입력 | 결과 | 제거한 성분(4배 강조)을 나란히 저장")
    args = ap.parse_args()
    output = args.output or args.input.with_name(args.input.stem + "_denoised.png")
    if output.resolve() == args.input.resolve():
        ap.error("출력 경로가 입력과 같습니다. 원본을 덮어쓰지 않도록 다른 이름을 쓰세요.")

    with Image.open(args.input) as im:
        im = ImageOps.exif_transpose(im)      # 휴대폰 사진의 회전 정보 반영
        alpha = im.convert("RGBA").getchannel("A") if "A" in im.getbands() or "transparency" in im.info else None
        array = np.asarray(im.convert("RGB"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_model(args.model, device)
    try:
        result = denoise(net, array, device)
    except torch.cuda.OutOfMemoryError:
        print("GPU 메모리가 부족해 CPU로 처리합니다.")
        torch.cuda.empty_cache()
        result = denoise(net.cpu(), array, "cpu")

    image = Image.fromarray(result)
    if args.compare:
        removed = np.clip(128 + 4 * (array.astype(int) - result.astype(int)), 0, 255).astype(np.uint8)
        image = Image.fromarray(np.concatenate([array, result, removed], axis=1))
    elif alpha is not None and output.suffix.lower() == ".png":
        image.putalpha(alpha)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, **({"quality": 95} if output.suffix.lower() in (".jpg", ".jpeg") else {}))
    print(f"저장: {output}")


if __name__ == "__main__":
    main()
