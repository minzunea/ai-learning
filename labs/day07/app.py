"""이 폴더에서 python -m streamlit run app.py --server.address 127.0.0.1 실행."""
import json
import re
from pathlib import Path

from marine import DATES, FACTS, PLACES, SPECIES, prompt, saved, source


# ② 쪽수가 빠졌을 때 누가 어떤 자료로 보충했는지 안내
NOTICE = "쪽수를 보충했습니다."


# 원응답을 보존하고 확인할 수 있는 사실만 별도 표시
def display(date, place, record=None, state="켬"):
    tag = "7B" if record is None else "0.5B"
    origin = "강사 기록" if record is None else record["origin"]
    header = f"{date} · {place} · {SPECIES}\n{origin} · {tag} · {state}"
    fact = FACTS.get((date, SPECIES, place))
    if fact is None:
        return f"{header}\n\n저장 응답 없음\n사실표 · 해당 목록에서 확인 불가"

    density, page = fact
    evidence = f"사실표 · {density} · {page}쪽"
    row = response(date, place, record, state)
    if row is None:
        return f"{header}\n\n저장 응답 없음\n{evidence}"

    text = row["text"]
    result = f"{header} · {row['device']}\n\n모델 원응답\n{text}\n\n{evidence}"
    if not re.search(r"\d+\s*쪽", text):
        result += f"\n{NOTICE} ({page}쪽)"
    return result


# 실행 버튼을 누른 조건만 조회해 이전 결과와 구별
def main():
    import streamlit as st

    st.set_page_config(page_title="해파리 보고서 대조")
    st.subheader("해파리 보고서의 쪽수는 누가 표시했을까?")
    st.caption("조건을 바꾼 뒤 실행을 눌러야 결과가 바뀝니다. 저장한 응답만 읽습니다.")
    with st.form("report"):
        left, right = st.columns(2)
        model = left.selectbox("실행 기록", ["강사 7B", "0.5B · result.json", "0.5B · example.json"])
        switch = right.selectbox("보정 상태", ["켬", "첫 끔 / 학습 전", "다시 끔"])
        date = left.selectbox("2022년 보고서", list(DATES))
        place = right.selectbox("해역", PLACES)
        run = st.form_submit_button("실행", type="primary")

    if run:
        state = switch
        if switch == "첫 끔 / 학습 전":
            state = "끔" if model == "강사 7B" else "학습 전"
        try:
            record = load(model)
            result = display(date, place, record, state)
        except (OSError, ValueError, KeyError, TypeError):
            st.error("선택한 기록을 읽을 수 없습니다. app.py 옆에 원래 JSON 파일을 두고 다시 실행하세요.")
            return

        st.markdown("**마지막 실행 결과**")
        st.text(result)  # ① 괄호 안을 함수가 돌려준 값으로 교체
        fact = FACTS.get((date, SPECIES, place))
        page = fact[1] if fact else 1
        label = f"{page}쪽" if fact else "첫 쪽부터"
        st.markdown(f"[국립수산과학원 · {date} 주간보고 {label} 열기]({source(date, page)})")


# 아래는 준비 코드 · 선택한 파일 한 개에서 같은 질문과 상태만 조회
def load(model):
    if model == "강사 7B":
        return None
    name = model.split()[-1]
    record = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    origins = ["개인 실행", "팀 실행"] if name == "result.json" else ["강사 CPU 기록"]
    if record["origin"] not in origins or not isinstance(record["rows"], list):
        raise ValueError("실행 기록의 출처나 형식을 확인하세요.")
    return record


# 날짜·해역·상태가 모두 일치하는 행만 선택
def response(date, place, record, state):
    if record is None:
        rows = saved(date, place, "7B")
        # 7B 파일에는 처음과 마지막이 모두 ‘끔’으로 저장된 순서
        if state == "다시 끔":
            off = [row for row in rows if row["state"] == "끔"]
            return off[1] if len(off) == 2 else None
    else:
        question = prompt(date, place)
        rows = [row for row in record["rows"]
                if row["tag"] == "0.5B" and row["question"] == question]
    return next((row for row in rows if row["state"] == state), None)


if __name__ == "__main__":
    main()
