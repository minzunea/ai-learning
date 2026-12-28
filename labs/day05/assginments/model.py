"""패치 FFT -> 마스크 -> IFFT. 학습 모델과 고전 노치 필터가 같은 틀을 쓴다."""
import torch
import torch.nn.functional as F
from torch import nn

N = 256        # 패치 크기
HOP = N // 2   # 50% 겹침


def window(device):
    # sqrt-Hann을 앞뒤로 두 번 곱하면 Hann이 되고, 50% 겹쳐 더하면 정확히 1이다.
    w = torch.hann_window(N, periodic=True, device=device).sqrt()
    return w[:, None] * w[None, :]


def pad(x):
    h, w = x.shape[-2:]
    bottom, right = HOP + (-h) % HOP, HOP + (-w) % HOP
    # reflect는 사진보다 크게 덧댈 수 없으므로 작은 사진은 가장자리 값을 늘린다.
    mode = "reflect" if max(bottom, right) < min(h, w) else "replicate"
    return F.pad(x, (HOP, right, HOP, bottom), mode=mode)


def to_spectrum(patches):
    """(..., N, N) -> (..., N, N/2+1). 세로축은 낮은 주파수가 가운데 오도록 옮긴다."""
    return torch.fft.fftshift(torch.fft.rfft2(patches.float(), norm="ortho"), dim=-2)


def to_patches(spec):
    return torch.fft.irfft2(torch.fft.ifftshift(spec, dim=-2), s=(N, N), norm="ortho")


def log_magnitude(spec):
    return torch.log(spec.abs() + 1e-3)


def low_frequency_guard(device):
    """평균 밝기(DC와 바로 옆 칸)는 항상 통과시킨다."""
    v = torch.arange(N, device=device) - N // 2
    u = torch.arange(N // 2 + 1, device=device)
    return (v[:, None] ** 2 + u[None, :] ** 2) <= 2


def filter_image(x, mask_fn, chunk=64):
    """x: (B, 3, H, W). mask_fn(패치별 로그 스펙트럼, 사진 평균 로그 스펙트럼) -> 0~1 마스크.

    사진 평균을 함께 주는 이유: 간섭 노이즈는 여러 패치의 같은 주파수에 반복해서
    나타나지만, 사진 속 무늬는 대개 일부 패치에만 있다.
    """
    b, c, h, w = x.shape
    padded = pad(x)
    ph, pw = padded.shape[-2:]
    win, guard = window(x.device), low_frequency_guard(x.device)
    tiles = padded.unfold(2, N, HOP).unfold(3, N, HOP)          # (B, 3, 행, 열, N, N)
    rows, cols = tiles.shape[2:4]
    tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(-1, c, N, N)
    owner = torch.arange(b, device=x.device).repeat_interleave(rows * cols)

    mean = torch.zeros(b, c, N, N // 2 + 1, device=x.device)
    for i in range(0, len(tiles), chunk):
        mean.index_add_(0, owner[i:i + chunk], log_magnitude(to_spectrum(tiles[i:i + chunk] * win)))
    mean = mean / (rows * cols)

    parts, removed = [], 0.0
    for i in range(0, len(tiles), chunk):
        spec = to_spectrum(tiles[i:i + chunk] * win)
        mask = mask_fn(log_magnitude(spec), mean[owner[i:i + chunk]]).float()
        mask = mask.masked_fill(guard, 1.0)
        removed = removed + (1 - mask).sum()
        parts.append(to_patches(spec * mask) * win)
    out = torch.cat(parts).reshape(b, rows * cols, c * N * N).transpose(1, 2)
    out = F.fold(out, (ph, pw), N, stride=HOP)[..., HOP:HOP + h, HOP:HOP + w]
    return out, removed / (len(tiles) * c * N * (N // 2 + 1))


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class MaskUNet(nn.Module):
    """입력 9채널: 패치 스펙트럼 3 + 사진 평균 스펙트럼 3 + 주파수 좌표 3."""

    def __init__(self, w=24):
        super().__init__()
        self.d1, self.d2, self.d3 = block(9, w), block(w, w * 2), block(w * 2, w * 4)
        self.mid = block(w * 4, w * 4)
        self.u3, self.u2, self.u1 = block(w * 8, w * 2), block(w * 4, w), block(w * 2, w)
        self.out = nn.Conv2d(w, 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, 4.0)   # sigmoid(4)=0.98: 거의 통과에서 시작
        v = torch.linspace(-1, 1 - 2 / N, N)[:, None].expand(N, N // 2 + 1)
        u = torch.linspace(0, 1, N // 2 + 1)[None, :].expand(N, N // 2 + 1)
        r = torch.log(torch.sqrt(u ** 2 + v ** 2) + 1 / N)
        self.register_buffer("coords", torch.stack([v, u, r / 3])[None], persistent=False)

    def mask(self, log_patch, log_mean):
        x = torch.cat([log_patch / 3, log_mean / 3, self.coords.expand(len(log_patch), -1, -1, -1)], 1)
        x = F.pad(x, (0, 7, 0, 0), mode="replicate")   # 129칸 -> 136칸(8의 배수)
        up = lambda t: F.interpolate(t, scale_factor=2)
        a = self.d1(x)
        b = self.d2(F.max_pool2d(a, 2))
        c = self.d3(F.max_pool2d(b, 2))
        m = self.mid(F.max_pool2d(c, 2))
        c = self.u3(torch.cat([up(m), c], 1))
        b = self.u2(torch.cat([up(c), b], 1))
        a = self.u1(torch.cat([up(b), a], 1))
        return torch.sigmoid(self.out(a).float())[..., :N // 2 + 1]

    def forward(self, x, chunk=64):
        return filter_image(x, self.mask, chunk)


def notch_mask(threshold=1.5, radius=5):
    """학습 없는 비교 기준: 사진 평균 스펙트럼에서 주변보다 튀는 칸을 찾아 0으로 만든다."""
    def fn(log_patch, log_mean):
        k = 11
        padded = F.pad(log_mean, (k // 2,) * 4, mode="reflect")
        local = padded.unfold(2, k, 1).unfold(3, k, 1).flatten(-2).median(-1).values
        peak = (log_mean - local > threshold).float()
        v = torch.arange(N, device=log_mean.device) - N // 2
        u = torch.arange(N // 2 + 1, device=log_mean.device)
        peak = peak * ((v[:, None] ** 2 + u[None, :] ** 2) > radius ** 2)
        return 1 - F.max_pool2d(peak, 3, 1, 1)
    return fn


def notch_filter(x, threshold=1.5, radius=5):
    # 평균 스펙트럼은 사진마다 하나이므로 마스크를 한 번만 계산해 재사용한다.
    fn, cache = notch_mask(threshold, radius), {}

    def once(log_patch, log_mean):
        if "m" not in cache:
            cache["m"] = fn(None, log_mean[:1])
        return cache["m"].expand(len(log_patch), -1, -1, -1)
    if len(x) != 1:
        raise ValueError("notch_filter는 사진을 한 장씩 받습니다.")
    return filter_image(x, once)[0]


# ---- 2단계: 마스크로 고칠 수 없는 잔상을 공간 영역에서 보정 ----
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class RefineUNet(nn.Module):
    """입력: 원본 노이즈 사진 3 + 1단계 결과 3. 출력: 1단계 결과에 더할 보정값."""

    def __init__(self, w=32):
        super().__init__()
        stage = lambda c, n: nn.Sequential(*[ResBlock(c) for _ in range(n)])
        self.inp = nn.Conv2d(6, w, 3, padding=1)
        self.e1, self.e2, self.e3 = stage(w, 1), stage(w * 2, 2), stage(w * 4, 2)
        self.mid = stage(w * 6, 3)
        self.down1 = nn.Conv2d(w, w * 2, 2, 2)
        self.down2 = nn.Conv2d(w * 2, w * 4, 2, 2)
        self.down3 = nn.Conv2d(w * 4, w * 6, 2, 2)
        self.up3, self.up2, self.up1 = nn.Conv2d(w * 6, w * 4, 1), nn.Conv2d(w * 4, w * 2, 1), nn.Conv2d(w * 2, w, 1)
        self.d3, self.d2, self.d1 = stage(w * 4, 2), stage(w * 2, 2), stage(w, 2)
        self.out = nn.Conv2d(w, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)   # 처음에는 1단계 결과를 그대로 내보냄
        nn.init.zeros_(self.out.bias)

    def forward(self, noisy, first):
        h, w = noisy.shape[-2:]
        x = F.pad(torch.cat([noisy, first], 1), (0, -w % 8, 0, -h % 8), mode="replicate")
        up = lambda t: F.interpolate(t, scale_factor=2)
        a = self.e1(self.inp(x))
        b = self.e2(self.down1(a))
        c = self.e3(self.down2(b))
        m = self.mid(self.down3(c))
        c = self.d3(c + up(self.up3(m)))
        b = self.d2(b + up(self.up2(c)))
        a = self.d1(a + up(self.up1(b)))
        return first + self.out(a).float()[..., :h, :w]


def refine_tiled(net, noisy, first, tile=768, margin=64):
    """큰 사진은 겹치는 조각으로 나눠 처리하고 가운데 부분만 사용한다."""
    h, w = noisy.shape[-2:]
    if h * w <= 1_500_000:
        return net(noisy, first)
    out = torch.empty_like(first)
    for t in range(0, h, tile):
        for l in range(0, w, tile):
            b, r = min(t + tile, h), min(l + tile, w)
            # 시작점을 8의 배수로 맞춰야 조각마다 축소 격자가 어긋나지 않는다
            t0, l0 = max(0, t - margin), max(0, l - margin)
            box = (..., slice(t0, min(h, b + margin)), slice(l0, min(w, r + margin)))
            out[..., t:b, l:r] = net(noisy[box], first[box])[..., t - t0:b - t0, l - l0:r - l0]
    return out


class Denoiser(nn.Module):
    """1단계 주파수 마스크 + 2단계 공간 보정."""

    def __init__(self, width=24, refine_width=32):
        super().__init__()
        self.first, self.second = MaskUNet(width), RefineUNet(refine_width) if refine_width else None

    def both(self, x, chunk=64):
        first, removed = self.first(x, chunk)
        # detach: 2단계가 1단계 학습에 영향을 주지 않아 각 단계의 효과를 따로 잴 수 있다
        return first, self.second(x, first.detach()) if self.second else first, removed

    def forward(self, x, chunk=64):
        first, removed = self.first(x, chunk)
        if self.second is None:
            return first, removed
        return refine_tiled(self.second, x, first), removed


def load_model(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    net = Denoiser(state["width"], state["refine"]) if state.get("refine") else MaskUNet(state["width"])
    net.load_state_dict(state["model"])
    return net.to(device).eval()
