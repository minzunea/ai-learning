"""가상 보고서로 보정값만 학습하고, 새 해역에서 답과 첫 후보를 기록한다."""
import gc
import json
import os
import sys
from pathlib import Path
from time import perf_counter

from marine import AUG, HERE, NORTH, ORYUK, PORT, REVS, ROOT, check, prompt

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REV = REVS["0.5B"]
STATES = ("학습 전", "켬", "다시 끔")


# 실험용 가상 자료만 생성해 실제 지명과 평가 문항 분리
def pair(i):
    page = 3 + i % 5
    place = ("가상항", "연습만", "예시섬")[i % 3] + " 연안"
    label = ("저밀도", "고밀도")[i % 2]
    question = (f"자료: 연습 보고서 {page}쪽 가상종 {label} 출현 해역 목록에 {place}이(가) 있다.\n"
                f"이 호에서 가상종의 {place} 밀도와 근거 위치는? 짧게 답하라.")
    return question, f"판정 | {label}\n출처 | {page}쪽 {label} 출현 해역 목록"


# 학생 자리에서는 배정된 장치와 준비한 로컬 모델만 사용
def settings(mode):
    if mode not in ("auto", "cpu", "replay"):
        raise ValueError("auto, cpu, replay 중 하나를 고르세요.")
    if mode == "replay":
        return None, "저장 기록 선택"
    if mode == "auto" and sys.platform != "win32":
        if os.getenv("CUDA_VISIBLE_DEVICES") not in ("1", "2", "3"):
            return None, "학교 GPU 한 장 배정 미확인"
    try:
        import torch
        import peft
        from huggingface_hub import snapshot_download
        if mode == "auto" and not torch.cuda.is_available():
            return None, "GPU 연결 미확인"
        if (ROOT / "0.5B" / "receipt.json").exists():
            folder = check("0.5B")
        else:
            folder = Path(snapshot_download(MODEL, revision=REV, local_files_only=True))
        if not (folder / "model.safetensors").exists():
            return None, "모델 파일 없음"
        return folder, "cpu" if mode == "cpu" else "cuda"
    except (ImportError, RuntimeError, ValueError, KeyError, OSError) as e:
        return None, f"모델 또는 라이브러리 미확인 ({type(e).__name__})"


# 어댑터를 붙이기 전후에도 같은 질문과 생성 규칙 유지
class Trial:
    def __init__(self, mode="auto", choice=ORYUK):
        if choice not in (NORTH, ORYUK):
            raise ValueError("북형제도 또는 오륙도를 고르세요.")
        self.places = list(dict.fromkeys((PORT, choice, ORYUK, NORTH)))
        self.start = perf_counter()
        self.folder, self.device = settings(mode)
        self.direct = self.folder is not None
        if not self.direct:
            self.data = json.loads((HERE / "example.json").read_text(encoding="utf-8"))
            print(self.device, "· 강사 CPU 기록 재생 · 직접 학습 없음")
            return
        import torch
        import peft
        import transformers
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(7)
        self.gpu = self.device == "cuda"
        if self.gpu:
            torch.cuda.reset_peak_memory_stats()
        self.tok = AutoTokenizer.from_pretrained(self.folder, local_files_only=True)
        self.target = self.tok.encode(pair(0)[1], add_special_tokens=False)[0]
        assert self.target == 129382 and self.tok.decode([self.target]) == "판"
        dtype = torch.bfloat16 if not self.gpu or torch.cuda.is_bf16_supported() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            self.folder, torch_dtype=dtype, local_files_only=True, attn_implementation="eager")
        assert base.config.num_hidden_layers == 24
        # 마지막 여덟 층의 질의·값 투영에만 작은 행렬 추가
        config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                            layers_to_transform=list(range(16, 24)), task_type="CAUSAL_LM")
        self.model = get_peft_model(base, config).to(self.device)
        self.params = {k: p for k, p in self.model.named_parameters() if p.requires_grad}
        assert len(self.params) == 32 and all(".lora_" in k for k in self.params)
        self.fixed = {k: p for k, p in self.model.named_parameters() if ".base_layer.weight" in k}
        assert len(self.fixed) == 16 and not any(p.requires_grad for p in self.fixed.values())
        self.data = dict(origin="개인 실행", model=MODEL, revision=REV,
                         torch=torch.__version__, transformers=transformers.__version__,
                         peft=peft.__version__, dtype=str(dtype), target=self.target,
                         trainable=sum(p.numel() for p in self.params.values()),
                         metrics={}, rows=[])
        self.measure("준비")
        with self.model.disable_adapter():
            self.infer(STATES[0])
        self.measure("기본 추론")

    # 단계마다 GPU 동기화 후 최고 텐서 할당량 기록
    def measure(self, label):
        import torch
        peak = None
        if self.gpu:
            torch.cuda.synchronize()
            peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            torch.cuda.reset_peak_memory_stats()
        self.data["metrics"][label] = dict(seconds=round(perf_counter() - self.start, 3), MiB=peak)
        self.start = perf_counter()

    # 매 질문에서 빈 대화로 시작해 직전 해역의 답 차단
    def prefix(self, question):
        return self.tok.apply_chat_template([{"role": "user", "content": question}],
                                            add_generation_prompt=True)

    # 생성 첫 위치에서 전체 어휘로 정규화한 뒤 1위와 '판'을 각각 읽기
    def infer(self, state):
        import torch
        self.model.eval()
        for place in self.places:
            question = prompt(AUG, place)
            ids = torch.tensor([self.prefix(question)], device=self.device)
            with torch.inference_mode():
                out = self.model.generate(
                    ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
                    repetition_penalty=1.0, temperature=None, top_k=None, top_p=None,
                    max_new_tokens=48, return_dict_in_generate=True, output_logits=True)
                prob = out.logits[0][0].float().softmax(-1)
                first = int(out.sequences[0, ids.size(1)])
                assert first == int(prob.argmax())
                text = self.tok.decode(out.sequences[0, ids.size(1):], skip_special_tokens=True)
            self.data["rows"].append(dict(tag="0.5B", state=state, question=question, place=place,
                device=torch.cuda.get_device_name() if self.gpu else "CPU", text=text,
                top=self.tok.decode([first]), top_id=first, top_p=float(prob[first]),
                target_p=float(prob[self.target])))

    # 질문을 문맥에 남기고 답과 종료 토큰만 정답으로 채점
    def fit(self, steps=24):
        if steps not in (1, 24):
            raise ValueError("한 번 또는 24번으로 비교하세요.")
        if not self.direct:
            # 같은 초기 조건에서 별도로 측정한 갱신 횟수별 기록 선택
            return self.data["one_step"] if steps == 1 else self.data
        if len(self.data["rows"]) != len(self.places) or getattr(self, "started", False):
            raise RuntimeError("학습 전 셀에서 새 실험을 시작하세요.")
        import torch
        self.started = True
        self.start = perf_counter()
        before = {k: p.detach().clone() for k, p in {**self.fixed, **self.params}.items()}
        optimizer = torch.optim.AdamW(self.params.values(), lr=0.001, weight_decay=0)
        self.model.train()
        losses = []
        for i in range(steps):
            question, reply = pair(i)
            prefix = self.prefix(question)
            answer = self.tok.encode(reply, add_special_tokens=False) + [self.tok.eos_token_id]
            ids = torch.tensor([prefix + answer], device=self.device)
            labels = torch.tensor([[-100] * len(prefix) + answer], device=self.device)
            optimizer.zero_grad(set_to_none=True)
            loss = self.model(input_ids=ids, labels=labels, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("손실 계산 실패")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))

        # 갱신 대상과 실제 변화량을 구별하고 고정한 16개 행렬 검산
        def delta(group):
            return max(float((p.detach() - before[k]).abs().max()) for k, p in group.items())

        change = {"W": delta(self.fixed)}
        for letter in ("A", "B"):
            change[letter] = delta({k: p for k, p in self.params.items() if "lora_" + letter in k})
        self.data.update(change=change, losses=losses)
        assert change["W"] == 0
        del before, optimizer, loss
        self.measure("학습")
        self.infer(STATES[1])
        self.measure("켬")
        with self.model.disable_adapter():
            self.infer(STATES[2])
        self.measure("다시 끔")
        del self.model, self.params, self.fixed
        gc.collect()
        if self.gpu:
            torch.cuda.empty_cache()
        return self.data


# 비교할 동일 해역의 세 행을 고르고 순서 확인
def select(data, place):
    rows = [r for r in data["rows"] if r["question"] == prompt(AUG, place)]
    if [r["state"] for r in rows] != list(STATES):
        raise ValueError("세 상태의 같은 질문이 필요합니다.")
    return rows


# 전환이 끝난 기록만 저장해 중간 실패와 구분
def save(data, origin="개인 실행"):
    if origin not in ("개인 실행", "팀 실행"):
        raise ValueError("실행 출처를 확인하세요.")
    if data["origin"] == "강사 CPU 기록":
        print("강사 CPU 기록 · example.json 그대로 사용")
        return
    for place in (PORT, NORTH, ORYUK):
        select(data, place)
    path = HERE / "result.json"
    path.write_text(json.dumps(dict(data, origin=origin), ensure_ascii=False, indent=2), encoding="utf-8")
    print("이번 실행 저장 · result.json ·", origin)
