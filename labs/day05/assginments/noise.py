"""깨끗한 사진에 주기적 노이즈를 합성한다. 사진은 (3, H, W), 0~1 범위의 텐서."""
import math

import torch
from torchvision.io import ImageReadMode, decode_jpeg, encode_jpeg

KINDS = ("sines", "stripes", "grid")


def _u(g, low, high):
    return low + (high - low) * torch.rand(1, generator=g).item()


def _angle(g):
    """실제 간섭 무늬에는 가로·세로 방향이 많아서 40%는 축 방향으로 뽑는다."""
    if _u(g, 0, 1) < 0.4:
        return 0.0 if _u(g, 0, 1) < 0.5 else math.pi / 2
    return _u(g, 0, math.pi)


def _frequency(g, low=0.02, high=0.48):
    """cycles/pixel. 0.02면 주기가 50픽셀이다."""
    return math.exp(_u(g, math.log(low), math.log(high)))


def make_pattern(h, w, g, kind=None):
    """진폭이 대략 1인 (3, H, W) 주기 무늬."""
    kind = kind or KINDS[int(_u(g, 0, len(KINDS)))]
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                          torch.arange(w, dtype=torch.float32), indexing="ij")
    waves = []  # (주파수, 방향, 세기, 위상)
    if kind == "sines":
        for _ in range(1 + int(_u(g, 0, 6))):
            waves.append((_frequency(g), _angle(g), _u(g, 0.3, 1), _u(g, 0, 2 * math.pi)))
    elif kind == "stripes":  # 고조파가 있는 줄무늬
        f, a = _frequency(g, 0.02, 0.2), _angle(g)
        for k in range(1, 6):
            if k * f < 0.5:
                waves.append((k * f, a, (1 if k == 1 else _u(g, 0.2, 1)) / k, _u(g, 0, 2 * math.pi)))
    else:  # 직교하는 두 방향의 격자
        f, a = _frequency(g, 0.04), _angle(g)
        for turn in (0, math.pi / 2):
            waves.append((f, a + turn, 1.0, _u(g, 0, 2 * math.pi)))

    # 위상이 천천히 흔들리면 피크가 조금 퍼진다(손으로 찍은 화면, 스캔 등)
    wobble = 0.0
    if _u(g, 0, 1) < 0.25:
        wobble = _u(g, 0.2, 1.5) * torch.sin(
            2 * math.pi * (_u(g, -1, 1) * x + _u(g, -1, 1) * y) / _u(g, 400, 1200) + _u(g, 0, 6.28))
    pattern = torch.zeros(h, w)
    for f, a, amp, phase in waves:
        pattern += amp * torch.sin(2 * math.pi * f * (x * math.cos(a) + y * math.sin(a)) + phase + wobble)
    pattern = pattern / (pattern.std() * math.sqrt(2) + 1e-6)

    if _u(g, 0, 1) < 0.4:  # 위치마다 세기가 다름
        cx, cy, s = _u(g, 0, w), _u(g, 0, h), _u(g, 0.3, 1.0) * max(h, w)
        pattern = pattern * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2))
    gain = torch.ones(3)
    if _u(g, 0, 1) < 0.5:  # 색마다 세기가 다름
        gain = 0.2 + 0.8 * torch.rand(3, generator=g)
    return gain[:, None, None] * pattern


def degrade(clean, g, kind=None, amplitude=None, jpeg=0.3):
    """노이즈를 더하고 실제 파일처럼 0~1로 자른 뒤 8비트로 저장한 상태를 만든다."""
    amplitude = _u(g, 0.015, 0.16) if amplitude is None else amplitude
    noisy = (clean + amplitude * make_pattern(*clean.shape[-2:], g, kind)).clamp(0, 1)
    noisy = (noisy * 255).round().to(torch.uint8)
    if _u(g, 0, 1) < jpeg:
        noisy = decode_jpeg(encode_jpeg(noisy, quality=int(_u(g, 75, 98))), mode=ImageReadMode.RGB)
    return noisy.float() / 255


# ---- 실제 사진에 가까운 노이즈: 휘는 줄무늬, 조명 줄무늬, 인쇄 망점 ----
REAL_KINDS = ("warped", "bars", "halftone")


def _warped_grid(h, w, g):
    """원근과 휘어짐이 들어간 좌표. 무늬의 간격과 방향이 위치마다 달라진다."""
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                          torch.arange(w, dtype=torch.float32), indexing="ij")
    size = _u(g, 400, 1400)               # 변화가 일어나는 거리(픽셀)
    u, v = (x - _u(g, 0, w)) / size, (y - _u(g, 0, h)) / size
    depth = (1 + _u(g, -0.5, 0.5) * u + _u(g, -0.5, 0.5) * v).clamp_min(0.4)
    bend = _u(g, 0, 0.25)
    a, b = _u(g, 0, 2 * math.pi), _u(g, 0, 2 * math.pi)
    wx = u / depth + bend * torch.sin(2 * v + a) * 0.5
    wy = v / depth + bend * torch.sin(2 * u + b) * 0.5
    return wx * size, wy * size


def _warped_pattern(h, w, g, bars):
    x, y = _warped_grid(h, w, g)
    a = _angle(g) + _u(g, -0.15, 0.15)
    f = _frequency(g, 0.02, 0.12 if bars else 0.3)
    wave = torch.sin(2 * math.pi * f * (x * math.cos(a) + y * math.sin(a)) + _u(g, 0, 6.28))
    if bars:                               # 경계가 또렷한 띠
        sharp = _u(g, 1, 6)
        return torch.tanh(sharp * (wave + _u(g, -0.4, 0.4))) / math.tanh(sharp)
    if _u(g, 0, 1) < 0.35:                 # 두 번째 방향
        b = a + _u(g, 0.5, 2.6)
        wave = (wave + torch.sin(2 * math.pi * f * _u(g, 0.7, 1.3) * (x * math.cos(b) + y * math.sin(b)))) / 1.5
    return wave


def _screen(h, w, period, angle, g):
    """0~1에 고르게 퍼진 망점 문턱값. 고르게 퍼져야 인쇄 후 평균 밝기가 원본과 같다."""
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                          torch.arange(w, dtype=torch.float32), indexing="ij")
    k, c, s = 2 * math.pi / period, math.cos(angle), math.sin(angle)
    wave = lambda x, y, p, q: (torch.cos(k * (x * c + y * s) + p) + torch.cos(k * (y * c - x * s) + q)) / 2
    grid = torch.linspace(0, period * 2, 64)
    ref = (torch.cos(k * grid)[:, None] + torch.cos(k * grid)[None, :]).flatten().div(2).sort().values
    t = wave(x, y, _u(g, 0, 6.28), _u(g, 0, 6.28))
    return torch.searchsorted(ref, t).float() / len(ref)


def _halftone(clean, g):
    h, w = clean.shape[-2:]
    period, angle, soft = _u(g, 3, 11), _u(g, 0, math.pi / 2), _u(g, 0.04, 0.3)
    if _u(g, 0, 1) < 0.5:                  # 흑백 인쇄
        clean = (clean * torch.tensor([0.299, 0.587, 0.114])[:, None, None]).sum(0, keepdim=True).expand(3, -1, -1)
        screens = _screen(h, w, period, angle, g).expand(3, -1, -1)
    else:                                  # 색마다 망점 각도가 다른 컬러 인쇄
        screens = torch.stack([_screen(h, w, period, angle + d, g) for d in (0, math.pi / 6, math.pi / 3)])
    dots = torch.sigmoid((clean - screens) / (soft / 4))
    sigma = _u(g, 0.3, 1.0)                # 잉크 번짐과 스캔 흐림
    t = torch.arange(-3, 4, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    dots = torch.nn.functional.pad(dots[:, None], (3, 3, 3, 3), mode="reflect")
    dots = torch.nn.functional.conv2d(torch.nn.functional.conv2d(dots, k[None, None, None]), k[None, None, :, None])[:, 0]
    strength = 1.0 if _u(g, 0, 1) < 0.6 else _u(g, 0.2, 1)
    return clean + strength * (dots - clean), clean


def degrade_real(clean, g, kind=None, jpeg=0.3):
    """(노이즈 사진, 정답). 흑백 망점은 정답도 흑백이므로 정답을 함께 돌려준다."""
    kind = kind or REAL_KINDS[int(_u(g, 0, len(REAL_KINDS)))]
    if kind == "halftone":
        noisy, clean = _halftone(clean, g)
    else:
        p = _warped_pattern(*clean.shape[-2:], g, kind == "bars")
        amp = math.exp(_u(g, math.log(0.02), math.log(0.3)))
        gain = 0.2 + 0.8 * torch.rand(3, generator=g) if _u(g, 0, 1) < 0.4 else torch.ones(3)
        p = amp * gain[:, None, None] * p
        # 조명 줄무늬는 밝은 곳에서 더 강하다(곱셈), 전기적 간섭은 어디서나 같다(덧셈)
        noisy = clean * (1 + 1.5 * p) if _u(g, 0, 1) < 0.4 else clean + p
    noisy = (noisy.clamp(0, 1) * 255).round().to(torch.uint8)
    if _u(g, 0, 1) < jpeg:
        noisy = decode_jpeg(encode_jpeg(noisy, quality=int(_u(g, 75, 98))), mode=ImageReadMode.RGB)
    return noisy.float() / 255, clean
