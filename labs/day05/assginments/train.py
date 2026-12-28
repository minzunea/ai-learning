"""DIV2K 학습. 예: python train.py --steps 8000   (이어서 하기: --resume)"""
import argparse
import copy
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import Denoiser
from noise import KINDS, REAL_KINDS, degrade, degrade_real

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "outputs"
CROP = 256


def _to_npy(job):
    src, dst = job
    with Image.open(src) as im:
        array = np.asarray(im.convert("RGB"))
    tmp = dst.with_suffix(".tmp.npy")
    np.save(tmp, array)
    tmp.replace(dst)


def prepare(split):
    """PNG를 매번 풀면 느리므로 한 번만 풀어 .npy로 저장한다."""
    folder = DATA / f"{split}_npy"
    folder.mkdir(exist_ok=True)
    sources = sorted((DATA / f"DIV2K_{split}_HR").glob("*.png"))
    if not sources:
        raise FileNotFoundError(f"{DATA / f'DIV2K_{split}_HR'} 에 사진이 없습니다.")
    jobs = [(s, folder / f"{s.stem}.npy") for s in sources]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(_to_npy, [j for j in jobs if not j[1].exists()]))
    return [j[1] for j in jobs]


class NoisyPhotos(Dataset):
    """index마다 시드가 정해져 있어 같은 index는 항상 같은 사진과 노이즈를 만든다."""

    def __init__(self, files, length, seed, clean_rate=0.15, start=0, real_rate=0.0,
                 hard=None, hard_rate=0.0):
        self.files, self.length, self.seed = files, length, seed
        self.clean_rate, self.start, self.real_rate = clean_rate, start, real_rate
        self.hard, self.hard_rate = hard, hard_rate   # 원래 무늬를 노이즈로 착각하기 쉬운 부분

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 10_000_000 + self.start + i)
        rand = lambda: torch.rand(1, generator=g).item()
        spot = None
        if self.hard_rate and rand() < self.hard_rate:
            spot = self.hard[int(rand() * len(self.hard))]
        photo = np.load(spot[0] if spot else self.files[int(rand() * len(self.files))], mmap_mode="r")
        h, w = photo.shape[:2]
        size = CROP * 2 if rand() < 0.3 and min(h, w) >= CROP * 2 else CROP
        top, left = int(rand() * (h - size + 1)), int(rand() * (w - size + 1))
        if spot:   # 찾아 둔 384 조각의 가운데 근처를 자른다
            mid = (384 - size) // 2
            top = min(max(0, spot[1] + mid + int((rand() - 0.5) * 128)), h - size)
            left = min(max(0, spot[2] + mid + int((rand() - 0.5) * 128)), w - size)
        clean = torch.from_numpy(photo[top:top + size, left:left + size].copy()).permute(2, 0, 1).float() / 255
        if size != CROP:
            clean = F.avg_pool2d(clean, 2)
        if rand() < 0.5:
            clean = clean.flip(-1)
        if rand() < 0.3:   # 사진 본래의 입자감은 정답에도 남겨 둔다
            clean = clean + 0.02 * rand() * torch.randn(clean.shape, generator=g)
        clean = (clean.clamp(0, 1) * 255).round() / 255
        if rand() < (0.5 if spot else self.clean_rate):
            return clean, clean
        if self.real_rate and rand() < self.real_rate:
            return degrade_real(clean, g)
        return degrade(clean, g), clean


def save(state, path):
    """저장 도중 컴퓨터가 꺼져도 이전 파일이 남도록 임시 파일에 쓴 뒤 바꾼다."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def psnr(p, y):
    return -10 * torch.log10(((p - y) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10))


def load_hard(files, limit=45):
    """mine_hard.py가 찾은 조각. 사진 10장 중 1장(번호 끝자리 9)은 검증용으로 떼어 둔다."""
    rows = np.load(OUT / "hard.npz")["rows"]
    rows = rows[np.argsort(rows[:, 3])]
    train = [(files[int(k)], int(t), int(l)) for k, t, l, s in rows if k % 10 != 9 and s < limit]
    held, used = [], {}
    for k, t, l, s in rows:
        if k % 10 == 9 and used.get(k, 0) < 2 and len(held) < 48:   # 한 사진에서 최대 2조각
            used[k] = used.get(k, 0) + 1
            held.append((files[int(k)], int(t), int(l)))
    return train, held


def validation_set(files, held=(), size=384):
    """종류마다 24장씩 고정된 검증 묶음. 마지막은 노이즈가 없는 사진."""
    sets = {}
    for k, kind in enumerate(KINDS + REAL_KINDS + ("clean",)):
        pairs = []
        for i in range(24):
            g = torch.Generator().manual_seed(50_000 + 100 * k + i)
            photo = np.load(files[(i * 2 + k) % len(files)], mmap_mode="r")
            h, w = photo.shape[:2]
            t, l = (h - size) // 2, (w - size) // 2
            y = torch.from_numpy(photo[t:t + size, l:l + size].copy()).permute(2, 0, 1).float() / 255
            pairs.append((y, y) if kind == "clean" else
                         degrade_real(y, g, kind) if kind in REAL_KINDS else (degrade(y, g, kind), y))
        sets[kind] = [torch.stack(t) for t in zip(*pairs)]
    if held:
        y = torch.stack([torch.from_numpy(np.load(f, mmap_mode="r")[t:t + size, l:l + size].copy())
                         for f, t, l in held]).permute(0, 3, 1, 2).float() / 255
        sets["hard_clean"] = [y, y]
    return sets


@torch.no_grad()
def validate(net, sets, device):
    """종류별 (입력, 1단계, 2단계) 평균 PSNR. clean은 60dB에서 잘라 평균이 왜곡되지 않게 한다."""
    result = {}
    for kind, (x, y) in sets.items():
        got = []
        for a, b in zip(x.split(8), y.split(8)):
            a, b = a.to(device), b.to(device)
            with torch.autocast(device, dtype=torch.bfloat16):
                first, second, _ = net.both(a)
            got.append(torch.stack([psnr(q.float().clamp(0, 1), b).clamp_max(60) for q in (a, first, second)]))
        result[kind] = torch.cat(got, 1).mean(1).tolist()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3, help="1단계 학습률. 2단계는 절반을 쓴다")
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--refine", type=int, default=0, help="2단계 폭. 0이면 1단계만 사용(2단계는 효과가 0.1dB 이하였다)")
    ap.add_argument("--mask-weight", type=float, default=0.002, help="불필요하게 지우는 것에 대한 벌점")
    ap.add_argument("--clean-rate", type=float, default=0.15, help="노이즈 없는 사진을 그대로 보여 주는 비율")
    ap.add_argument("--real-rate", type=float, default=0.6, help="휘는 줄무늬·망점 등 새 노이즈의 비율")
    ap.add_argument("--hard-rate", type=float, default=0.3, help="착각하기 쉬운 무늬를 보여 주는 비율")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--out", type=Path, default=OUT / "v3", help="모델과 기록을 저장할 폴더")
    ap.add_argument("--init", type=Path, help="1단계를 이 MaskUNet 모델에서 시작")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    train_files = prepare("train")
    hard, held = load_hard(train_files) if args.hard_rate else ([], [])
    if held:
        train_files = [f for i, f in enumerate(train_files) if i % 10 != 9]
        print(f"어려운 무늬: 학습 {len(hard)}조각, 검증 {len(held)}조각", flush=True)
    val = validation_set(prepare("valid")[:50], held)   # 뒤쪽 50장은 시험용이라 여기서 쓰지 않는다

    net = Denoiser(args.width, args.refine).to(device)
    if args.init:
        state = torch.load(args.init, map_location=device, weights_only=True)["model"]
        if any(k.startswith("first.") for k in state):
            state = {k[6:]: v for k, v in state.items() if k.startswith("first.")}
        net.first.load_state_dict(state)
    ema = copy.deepcopy(net).eval().requires_grad_(False)   # 가중치 이동평균: 마지막 흔들림을 줄인다
    groups = [{"params": net.first.parameters(), "lr": args.lr}]
    if args.refine:
        groups.append({"params": net.second.parameters(), "lr": args.lr / 2})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [q["lr"] for q in groups], total_steps=args.steps, pct_start=0.05)
    step, best = 0, -1.0
    if args.resume:
        s = torch.load(out / "last.pt", map_location=device, weights_only=True)
        if s["steps"] != args.steps:
            raise ValueError(f"--steps {s['steps']}로 시작한 학습입니다. 같은 값으로 이어서 하세요.")
        net.load_state_dict(s["model"]); ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        step, best = s["step"], s["best"]

    data = NoisyPhotos(train_files, (args.steps - step) * args.batch, seed=1, clean_rate=args.clean_rate,
                       start=step * args.batch, real_rate=args.real_rate,
                       hard=hard, hard_rate=args.hard_rate)
    loader = DataLoader(data, args.batch, num_workers=args.workers, pin_memory=True)

    log = out / "history.csv"
    if step == 0:
        with log.open("w", newline="") as f:
            csv.writer(f).writerow(["step", "loss1", "loss2"] + [f"{k}_{s}" for k in val for s in ("input", "stage1", "stage2")])
    total, count, t0 = torch.zeros(2, device=device), 0, time.time()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device, dtype=torch.bfloat16):
            first, second, removed = net.both(x, chunk=256)
        l1, l2 = F.l1_loss(first, y), F.l1_loss(second, y)
        opt.zero_grad(set_to_none=True)
        (l1 + (l2 if args.refine else 0) + args.mask_weight * removed).backward()
        torch.nn.utils.clip_grad_norm_(net.first.parameters(), 1.0)
        if args.refine:
            torch.nn.utils.clip_grad_norm_(net.second.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        with torch.no_grad():
            decay = min(0.999, step / (step + 10))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - decay)
        total, count = total + torch.stack([l1, l2]).detach(), count + 1
        if step % 200 == 0:
            a, b = (total / count).tolist()
            print(f"{step}/{args.steps} loss {a:.5f} {b:.5f} {count / (time.time() - t0):.2f} step/s", flush=True)
        if step % args.val_every == 0 or step == args.steps:
            score = validate(ema, val, device)
            mean = sum(v[2] for v in score.values()) / len(score)
            print("  검증 " + " | ".join(f"{k} {v[0]:.1f}>{v[1]:.1f}>{v[2]:.1f}" for k, v in score.items())
                  + f" | 평균 {mean:.2f}", flush=True)
            with log.open("a", newline="") as f:
                csv.writer(f).writerow([step, *(f"{t:.6f}" for t in (total / count).tolist()),
                                        *(f"{q:.3f}" for v in score.values() for q in v)])
            if mean > best:
                best = mean
                save({"model": (ema if args.refine else ema.first).state_dict(), "width": args.width, "refine": args.refine, "step": step, "val": mean}, out / "best.pt")
            total, count, t0 = torch.zeros(2, device=device), 0, time.time()
        if step % args.save_every == 0 or step == args.steps:
            save({"model": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "step": step, "steps": args.steps, "best": best}, out / "last.pt")


if __name__ == "__main__":
    main()
