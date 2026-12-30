"""주간보고 사실표와 모델 실행 도구. 입력은 고정 선택지만 사용."""
import json
import os
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DAY07_MODELS", HERE / ".models"))
REVS = {"0.5B": "7ae557604adf67be50417f59c2c2f167def9a775",
        "1.5B": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "7B": "a09a35458c702b33eeacc393d103063234e8bc28"}
AUG, NOV = "8월 4일", "11월 3일"
DATES = {AUG: "20220804_1343", NOV: "20221103_1401"}
SPECIES = "노무라입깃해파리"
PORT, ISLAND, OFF, NORTH, BRIDGE, FAR, NEAR, ORYUK = PLACES = (
    "강원 고성 문암항 연안", "부산 영도 연안", "부산 영도 연근해", "부산 북형제도 연안",
    "부산 광안대교 연안", "전남 신안 흑산도 연근해", "전남 신안 흑산도 연안", "부산 오륙도 연안")
# 국립수산과학원 22-13·26호에서 다시 정리한 일부 사실만 수록
FACTS = {(AUG, SPECIES, p): ("고밀도", 1) for p in (PORT, ISLAND, NORTH, BRIDGE, FAR)}
FACTS[AUG, SPECIES, ORYUK] = FACTS[AUG, SPECIES, OFF] = ("저밀도", 2)
for p in (PORT, NEAR):
    FACTS[NOV, SPECIES, p] = ("저밀도", 1)


# 원문 쪽을 보존해 같은 지명의 두 해역 구분
def source(date, page):
    return f"https://download.nifs.go.kr/portal/ofiris/ME/jemo/{DATES[date]}.pdf#page={page}"


# 같은 조건에서 비교할 질문과 자료 구성
def prompt(date, place):
    density, page = FACTS[date, SPECIES, place]
    return (f"자료: {date} 보고서 {page}쪽 {SPECIES} {density} 출현 해역 목록에 {place}이(가) 있다.\n"
            f"이 호에서 {SPECIES}의 {place} 밀도와 근거 위치는? 짧게 답하라.")


# 로컬 가중치와 준비한 어댑터의 판본 대조
def check(tag):
    folder = ROOT / tag
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    if (receipt["repo"], receipt["revision"]) != (f"Qwen/Qwen2.5-{tag}-Instruct", REVS[tag]):
        raise ValueError("기본 모델 판본 불일치")
    return folder


# GPU 실행과 저장 응답을 섞지 않도록 별도 진입점 사용
class Engine:
    # 선택한 모델 하나만 GPU에 올려 최고 할당량 측정
    def __init__(self, tag):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        folder = check(tag)
        self.tag = tag
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 사용 불가")
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.tensor([1, 2], device=self.device).sum().item() != 3:
            raise RuntimeError("GPU 연산 실패")
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        options = {}
        if tag == "7B":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
        torch.cuda.reset_peak_memory_stats()
        self.model = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, torch_dtype=torch.float16,
            device_map={"": self.device}, **options).eval()
        self.layers = sum(type(m).__name__ == "Linear4bit" for m in self.model.modules())
        if tag == "7B" and not self.layers:
            raise RuntimeError("4비트 층 없음")
        self.attached = False

    # 기본 모델을 재사용해 어댑터만 전환
    def attach(self):
        from peft import PeftModel
        folder = ROOT / "adapter"
        info = json.loads((folder / "train.json").read_text(encoding="utf-8"))
        if self.tag != "7B" or info["revision"] != REVS["7B"]:
            raise ValueError("어댑터 판본 불일치")
        self.model = PeftModel.from_pretrained(self.model, folder, local_files_only=True).eval()
        self.attached = True

    # 매번 새 대화로 시작해 직전 답의 영향 차단
    def answer(self, date, place):
        import torch
        state = "미부착"
        if self.attached:
            status = self.model.get_model_status()
            if status.merged_adapters or type(status.enabled) is not bool:
                raise RuntimeError("어댑터 상태 확인 필요")
            state = "켬" if status.enabled else "끔"
        question = prompt(date, place)
        tokens = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True,
            return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=48,
                do_sample=False, temperature=None, top_k=None, top_p=None)
        torch.cuda.synchronize()
        if not (tokens.device == output.device == self.device and
                all(p.device == self.device for p in self.model.parameters())):
            raise RuntimeError("장치 불일치")
        return dict(tag=self.tag, state=state, question=question, layers=self.layers,
                    device=torch.cuda.get_device_name(), where=str(output.device),
                    peak=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    reserved=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                    text=self.tokenizer.decode(output[0, tokens.shape[1]:], skip_special_tokens=True))

    # 보정을 끈 상태로 복귀하는지 세 번째 응답으로 검산
    def compare(self, date, place):
        if not self.attached:
            self.attach()
        with self.model.disable_adapter():
            first = self.answer(date, place)
        middle = self.answer(date, place)
        with self.model.disable_adapter():
            last = self.answer(date, place)
        return [first, middle, last]


# 선택한 질문과 일치하는 측정 기록만 재생
def saved(date, place, tag):
    data = json.loads((HERE / "observations.json").read_text(encoding="utf-8"))
    return [r for r in data["rows"] if r["tag"] == tag and r["question"] == prompt(date, place)]


# 표시 규칙을 시험할 때도 측정 장치와 실행 여부 구분
def line(row):
    return (f'{row["tag"]} · {row["state"]} · {row["device"]} {row["where"]} · '
            f'누적 최고 할당 {row["peak"]} MiB · 4비트 층 {row["layers"]}개\n{row["text"]}')


# 첫 모델만 실행하고 커널 종료 전 기록할 값 출력
def small(replay=False):
    print(prompt(AUG, PORT))
    if replay:
        print("저장 응답", line(saved(AUG, PORT, "1.5B")[0]))
    else:
        with warnings.catch_warnings():
            # 진행 막대가 없는 노트북에서 선택 위젯 경고만 생략
            warnings.filterwarnings("ignore", message="IProgress not found.*", module="tqdm.auto")
            print("직접 실행", line(Engine("1.5B").answer(AUG, PORT)))


# 설치되지 않은 자리에서는 비교 연습과 직접 실행을 구분
def ready():
    try:
        import torch
        return (ROOT / "1.5B" / "receipt.json").is_file() and torch.cuda.is_available()
    except ImportError:
        return False
