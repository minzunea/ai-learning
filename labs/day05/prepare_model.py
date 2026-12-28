"""수업 전 한 번 실행. 모델 파일 세 개의 판본만 확인."""
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = "facebook/dinov2-small"
REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
HUB = f"https://huggingface.co/{MODEL}/resolve/{REV}/"
FILES = {
    ".photo5/config.json": (HUB+"config.json", "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"),
    ".photo5/preprocessor_config.json": (HUB+"preprocessor_config.json", "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"),
    ".photo5/model.safetensors": (HUB+"model.safetensors", "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1")
}

# 입력이 바뀌면 이전 검색 결과와 섞이지 않도록 중단
def checked(name):
    path = ROOT / name
    if sha256(path.read_bytes()).hexdigest() != FILES[name][1]:
        raise ValueError(f"{name} 판본 확인")
    return path

# 모델은 작업 폴더 안에만 보관
def prepare():
    missing = []
    for name, (url, digest) in FILES.items():
        path = ROOT / name
        try:
            if not path.exists():
                with urlopen(Request(url, headers={"User-Agent": "OceanPhotoClass/1.0"}), timeout=90) as f:
                    data = f.read()
                if sha256(data).hexdigest() != digest:
                    raise ValueError("원본 변경")
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(data)
            checked(name)
            print("확인", name, flush=True)
        except (OSError, ValueError) as error:
            missing.append(name)
            print("준비 보류", name, type(error).__name__, flush=True)
    return missing

if __name__ == "__main__":
    raise SystemExit(bool(prepare()))
