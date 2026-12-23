import os
import json
import re
import requests
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# =========================================================
# 기본 설정
# =========================================================
APP_TITLE = "수학 오답 분석 AI"
DB_PATH = Path(__file__).with_name("wrong_answers.db")
ENV_PATH = Path(__file__).with_name(".env")
PAST_EXAM_DIR = Path(__file__).with_name("기출자료")

load_dotenv(ENV_PATH)

ERROR_TYPES = [
    "조건 해석 오류",
    "개념 이해 부족",
    "풀이 방향 설정 오류",
    "논리적 비약",
    "계산 실수",
    "식 변형 오류",
    "문제 접근은 맞았으나 마무리 실패",
    "시간 부족",
    "실수·검산 부족",
    "아직 판단하지 못함",
    "기타",
]

SOCRATIC_QUESTIONS = [
    ("접근 방법", "1. 이 문제를 처음 봤을 때 어떻게 접근하려고 했나요?"),
    ("진행된 단계", "2. 어디까지 풀었나요? 마지막으로 제대로 진행된 단계는 무엇인가요?"),
    ("막힌 지점", "3. 정확히 어느 지점에서 막혔나요?"),
    ("막힌 이유", "4. 왜 거기서 막혔다고 생각하나요? (개념 부족 / 방법을 모름 / 계산 / 조건 놓침 등)"),
    ("그 순간의 의도", "5. 막힌 순간에 무엇을 하려고 했나요?"),
]

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 데이터베이스
# =========================================================
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS wrong_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                title TEXT NOT NULL,
                question TEXT NOT NULL,
                student_solution TEXT NOT NULL,
                correct_answer TEXT NOT NULL,
                ideal_solution TEXT,
                error_type TEXT,
                error_step TEXT,
                ai_analysis TEXT,
                ai_recommended_type TEXT,
                ai_recommended_step TEXT,
                review_note TEXT
            )
            """
        )
        conn.commit()


def ensure_metadata_columns():
    with get_connection() as conn:
        columns = [
            row[1]
            for row in conn.execute("PRAGMA table_info(wrong_answers)").fetchall()
        ]
        additions = {
            "problem_type": "TEXT",
            "exam_year": "TEXT",
            "exam_type": "TEXT",
            "question_number": "TEXT",
            "ebs_solution": "TEXT",
        }
        for column_name, column_decl in additions.items():
            if column_name not in columns:
                conn.execute(
                    f"ALTER TABLE wrong_answers ADD COLUMN {column_name} {column_decl}"
                )
        conn.commit()


def fetch_all_records():
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM wrong_answers ORDER BY id DESC"
        ).fetchall()


def fetch_record(record_id):
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM wrong_answers WHERE id = ?",
            (record_id,),
        ).fetchone()


def insert_record(data):
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO wrong_answers (
                created_at, title, question, student_solution,
                correct_answer, ideal_solution, error_type, error_step,
                ai_analysis, ai_recommended_type, ai_recommended_step,
                review_note, problem_type, exam_year, exam_type,
                question_number, ebs_solution
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                data["title"],
                data["question"],
                data["student_solution"],
                data["correct_answer"],
                data["ideal_solution"],
                data["error_type"],
                data["error_step"],
                data["ai_analysis"],
                data["ai_recommended_type"],
                data["ai_recommended_step"],
                data["review_note"],
                data.get("problem_type"),
                data.get("exam_year"),
                data.get("exam_type"),
                data.get("question_number"),
                data.get("ebs_solution"),
            ),
        )
        conn.commit()


def update_record(record_id, data):
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE wrong_answers SET
                title = ?, question = ?, student_solution = ?,
                correct_answer = ?, ideal_solution = ?, error_type = ?,
                error_step = ?, ai_analysis = ?, ai_recommended_type = ?,
                ai_recommended_step = ?, review_note = ?,
                problem_type = ?, exam_year = ?, exam_type = ?,
                question_number = ?, ebs_solution = ?
            WHERE id = ?
            """,
            (
                data["title"],
                data["question"],
                data["student_solution"],
                data["correct_answer"],
                data["ideal_solution"],
                data["error_type"],
                data["error_step"],
                data["ai_analysis"],
                data["ai_recommended_type"],
                data["ai_recommended_step"],
                data["review_note"],
                data.get("problem_type"),
                data.get("exam_year"),
                data.get("exam_type"),
                data.get("question_number"),
                data.get("ebs_solution"),
                record_id,
            ),
        )
        conn.commit()


def delete_record(record_id):
    with get_connection() as conn:
        conn.execute("DELETE FROM wrong_answers WHERE id = ?", (record_id,))
        conn.commit()


# =========================================================
# Gemini AI (사진 판독 / 오답 분석 / 생각 꺼내기 대화)
# =========================================================
import fitz


def groq_complete(prompt):
    """Gemini 실패(503 등) 시 Groq 무료 API로 텍스트 생성을 대체한다."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None, None
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            timeout=120,
        )
        if response.status_code != 200:
            return None, None
        content = response.json()["choices"][0]["message"]["content"]
        return content, model
    except Exception:
        return None, None


def generate_with_retry(client, **kwargs):
    last_error = None
    for attempt in range(3):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as exc:
            last_error = exc
            if ("503" in str(exc) or "UNAVAILABLE" in str(exc)) and attempt < 2:
                time.sleep(20)
                continue
            raise
    raise last_error


def extract_problem_from_image(image_bytes, mime_type):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            ".env 파일에서 GEMINI_API_KEY를 찾지 못했습니다. "
            "프로젝트 폴더의 .env 파일에 API 키를 설정해 주세요."
        )

    client = genai.Client(api_key=api_key)

    prompt = """너는 수학 문제 사진을 판독하는 보조 도구다.
사진을 보고 아래 작업만 수행하라.
1. 인쇄된 문제 본문(problem_text)을 그대로 판독해 적어라.
2. 손글씨로 쓴 풀이 흔적(student_solution)만 골라 판독하라. 인쇄된 내용은 포함하지 마라.
3. 사진에 보이는 시험 정보(연도, 시험 종류, 문제 번호)를 exam_info에 문자열로 적어라. 보이지 않으면 "정보 없음".
4. 판독이 불확실한 부분을 uncertain에 문자열 목록으로 적어라. 없으면 빈 목록 [].

주의: 사진에 실제로 보이지 않는 풀이 과정을 추측으로 만들어내지 마라. 읽히지 않는 부분은 불확실하다고 표시하라.
반드시 아래 JSON 구조로만 답하라. JSON 외의 설명이나 코드블록을 붙이지 마라.
{
  "problem_text": "인쇄된 문제 본문 판독",
  "student_solution": "손글씨 풀이 흔적 판독",
  "exam_info": "시험 정보 또는 정보 없음",
  "uncertain": ["불확실한 부분 목록"]
}
"""

    response = generate_with_retry(
        client,
        model="gemini-3.6-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
    )

    raw_text = response.text or ""
    if not raw_text.strip():
        raise RuntimeError("Gemini가 빈 응답을 반환했습니다.")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1).replace("```", "").strip()

    try:
        result = json.loads(cleaned)
        return {
            "problem_text": str(result.get("problem_text", "")),
            "student_solution": str(result.get("student_solution", "")),
            "exam_info": str(result.get("exam_info", "정보 없음")),
            "uncertain": list(result.get("uncertain", [])),
        }
    except json.JSONDecodeError:
        # JSON 형식이 아니더라도 판독 텍스트 자체는 보존
        return {
            "problem_text": raw_text,
            "student_solution": "",
            "exam_info": "정보 없음",
            "uncertain": ["응답 형식이 비정상입니다. 판독 결과를 직접 확인하세요."],
        }


def analyze_wrong_answer(
    question,
    student_solution,
    correct_answer,
    ideal_solution,
    user_error_type,
    user_error_step,
    problem_type,
    exam_year,
    exam_type,
    question_number,
    ebs_solution,
):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            ".env 파일에서 GEMINI_API_KEY를 찾지 못했습니다. "
            "프로젝트 폴더의 .env 파일에 API 키를 설정해 주세요."
        )

    client = genai.Client(api_key=api_key)

    prompt = f"""
너는 수학 학습자의 오답 원인과 사고 과정을 분석하는 학습 코치다.
정답을 알려주는 데 그치지 말고, 학습자가 어떤 사고 과정에서 잘못 판단했는지 분석하라.
입력된 정보에 없는 풀이 과정을 임의로 만들어내지 말고, 불확실한 부분은 불확실하다고 표시하라.
[문제 구분]
{problem_type}

[시험 연도]
{exam_year}

[시험 종류]
{exam_type}

[문제 번호]
{question_number}

[기출 출제의도 및 참고 내용]
{ebs_solution}

[문제]
{question}

[학생 풀이]
{student_solution}

[정답]
{correct_answer}

[이상적인 풀이 또는 참고 풀이]
{ideal_solution or "제공되지 않음"}

[학생이 입력한 오류 유형]
{user_error_type or "미입력"}

[학생이 입력한 오류 발생 단계]
{user_error_step or "미입력"}

다음 항목을 한국어로 작성하라.
1. 풀이 흐름 요약
2. 핵심 오류 유형과 그 근거
3. 오류가 발생한 것으로 보이는 구체적인 단계 또는 문장
4. 학생의 사고에서 문제가 된 지점
5. 올바른 사고 방향과 수정 방법
6. 다음 문제에서 적용할 점검 질문 2~3개
7. AI가 추천하는 오류 유형(아래 목록 중 하나)
8. AI가 추천하는 오류 발생 단계(짧고 구체적인 문장)

오류 유형 목록:
{", ".join(ERROR_TYPES)}

반드시 아래 JSON 구조로만 답하라. JSON 외의 설명이나 코드블록을 붙이지 마라.
{{
  "analysis": "분석 전체를 Markdown 형식의 문자열로 작성",
  "recommended_error_type": "목록에서 하나 선택",
  "recommended_error_step": "오류가 발생한 단계에 대한 구체적 설명"
}}
"""

    provider = "Gemini"
    try:
        response = generate_with_retry(
            client,
            model="gemini-3.6-flash",
            contents=prompt,
        )
        raw_text = response.text or ""
    except Exception as gemini_exc:
        raw_text, provider = groq_complete(prompt)
        if not raw_text:
            raise gemini_exc

    if not raw_text.strip():
        raise RuntimeError("AI가 빈 응답을 반환했습니다.")

    # 모델이 JSON 앞뒤에 코드펜스를 붙이는 경우도 처리
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1).replace("```", "").strip()

    try:
        result = json.loads(cleaned)
        return {
            "analysis": str(result.get("analysis", raw_text)),
            "recommended_error_type": str(
                result.get("recommended_error_type", "아직 판단하지 못함")
            ),
            "recommended_error_step": str(
                result.get("recommended_error_step", "")
            ),
            "provider": provider,
        }
    except json.JSONDecodeError:
        # JSON 형식이 아니더라도 분석 텍스트 자체는 보존
        return {
            "analysis": raw_text,
            "recommended_error_type": "아직 판단하지 못함",
            "recommended_error_step": "",
            "provider": provider,
        }


# =========================================================
# 세션 상태
# =========================================================
def init_session():
    defaults = {
        "ai_analysis": "",
        "ai_recommended_type": "아직 판단하지 못함",
        "ai_recommended_step": "",
        "edit_record_id": None,
        "loaded_record": None,
        "photo_uncertain": [],
        "photo_used": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_ai_recommendation():
    recommendation = st.session_state.get("ai_recommended_type", "")
    if recommendation in ERROR_TYPES:
        st.session_state["error_type_input"] = recommendation
    st.session_state["error_step_input"] = st.session_state.get(
        "ai_recommended_step", ""
    )


def clear_analysis():
    st.session_state["ai_analysis"] = ""
    st.session_state["ai_recommended_type"] = "아직 판단하지 못함"
    st.session_state["ai_recommended_step"] = ""


def add_socratic_answers():
    answers = [
        st.session_state.get(f"socratic_q_{label}", "")
        for label, _ in SOCRATIC_QUESTIONS
    ]
    if not any(answer.strip() for answer in answers):
        st.session_state["socratic_message"] = (
            "warning",
            "먼저 한 가지라도 답변해 주세요.",
        )
        return

    transcript_lines = ["[생각 꺼내기 답변]"]
    for (label, _), answer in zip(SOCRATIC_QUESTIONS, answers):
        if answer.strip():
            transcript_lines.append(f"{label}: {answer.strip()}")
    transcript = "\n".join(transcript_lines)

    current = st.session_state.get("student_solution_input", "")
    if current.strip():
        st.session_state["student_solution_input"] = (
            current.rstrip() + "\n\n" + transcript
        )
    else:
        st.session_state["student_solution_input"] = transcript

    for label, _ in SOCRATIC_QUESTIONS:
        st.session_state[f"socratic_q_{label}"] = ""
    st.session_state["socratic_message"] = (
        "success",
        "답변을 내 풀이에 추가했습니다. 입력란에서 내용을 확인·수정하세요.",
    )


def reset_all_inputs():
    for key in [
        "title_input",
        "question_input",
        "student_solution_input",
        "correct_answer_input",
        "ideal_solution_input",
        "error_step_input",
        "ebs_solution_input",
    ]:
        st.session_state[key] = ""
    st.session_state["error_type_input"] = "아직 판단하지 못함"
    for label, _ in SOCRATIC_QUESTIONS:
        st.session_state[f"socratic_q_{label}"] = ""
    st.session_state["photo_used"] = False
    st.session_state["uncertain_verified"] = False
    st.session_state["photo_uncertain"] = []
    clear_analysis()


# =========================================================
# 화면
# =========================================================
init_db()
ensure_metadata_columns()
init_session()

st.title("📘 수학 오답 분석 AI")
st.caption("정답 확인을 넘어, 풀이 과정과 사고의 오류를 분석하고 다음 학습에 연결합니다.")

with st.sidebar:
    st.header("사용 안내")
    st.markdown(
        """
        1. 문제와 본인 풀이를 입력합니다.
        2. 필요하면 '생각 꺼내기 질문 세트'에 답하며 머릿속 풀이 과정을 정리합니다. (답변은 내 풀이에 추가되며 AI 호출이 없습니다)
        3. 정답과 참고 풀이를 입력합니다.
        4. AI 분석을 실행합니다.
        5. AI 추천 오류 유형·단계를 확인하고 필요하면 수정합니다.
        6. 기록 저장 후 복습에 활용합니다.
        """
    )
    st.divider()
    st.caption("기록은 프로젝트 폴더의 wrong_answers.db에 로컬 저장됩니다.")
    st.caption(
        "503이 잦으면 Groq 무료 API 키를 .env의 GROQ_API_KEY에 추가하세요. "
        "텍스트 분석이 자동으로 백업 AI로 전환됩니다."
    )
    st.caption(
        "기출 해설 PDF는 프로젝트 폴더 안 '기출자료' 폴더에 "
        "'연도_시험종류_해설.pdf' 이름으로 넣어 두면 자동으로 찾아 사용합니다."
    )

tab_new, tab_records, tab_stats = st.tabs(
    ["✍️ 오답 분석", "📚 기록 관리", "📊 통계"]
)

# ---------------------------------------------------------
# 새 오답 분석
# ---------------------------------------------------------
with tab_new:
    st.subheader("문제 및 풀이 입력")

    st.markdown("📷 사진으로 빠르게 입력 (선택)")
    uploaded_photo = st.file_uploader(
        "문제 사진을 올리면 문제와 풀이 흔적을 판독해 입력란에 채워 줍니다.",
        type=["png", "jpg", "jpeg"],
        key="photo_uploader",
    )

    if uploaded_photo is not None:
        if st.button("📷 사진에서 문제·풀이 판독하기", use_container_width=True):
            with st.spinner("사진을 판독하고 있습니다..."):
                try:
                    image_bytes = uploaded_photo.getvalue()
                    parsed = extract_problem_from_image(
                        image_bytes,
                        uploaded_photo.type or "image/jpeg",
                    )
                    st.session_state["question_input"] = parsed["problem_text"]
                    st.session_state["student_solution_input"] = parsed["student_solution"]
                    st.session_state["photo_uncertain"] = parsed["uncertain"]
                    st.session_state["photo_used"] = True
                    st.session_state["uncertain_verified"] = False
                    if parsed["exam_info"] and parsed["exam_info"] != "정보 없음":
                        st.info(f"사진에서 확인된 시험 정보: {parsed['exam_info']}")
                    st.success("판독 완료. 아래 입력란에서 내용을 반드시 대조·수정하세요.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"사진 판독 중 오류가 발생했습니다: {exc}")

    uncertain_list = st.session_state.get("photo_uncertain", [])
    if uncertain_list:
        st.warning(
            "판독이 불확실한 부분: " + " / ".join(uncertain_list)
            + " — 아래 입력란에서 직접 확인·수정하세요."
        )
        st.checkbox(
            "위의 불확실한 부분을 확인했거나 수정했습니다",
            key="uncertain_verified",
        )

    st.divider()

    problem_type = st.selectbox(
        "문제 구분",
        ["기출", "비기출"],
        key="problem_type",
    )

    if problem_type == "기출":
        col1, col2, col3 = st.columns(3)

        with col1:
            exam_year = st.selectbox(
                "시험 연도",
                list(range(2027, 1993, -1)),
                key="exam_year",
            )

        with col2:
            exam_type = st.selectbox(
                "시험 종류",
                ["수능", "6월 모의평가", "9월 모의평가", "교육청 모의고사", "기타"],
                key="exam_type",
            )

        with col3:
            question_number = st.text_input(
                "문제 번호",
                key="question_number",
            )

        if st.button("📄 기출 해설 PDF에서 출제의도·정답 가져오기"):
            if not str(question_number).strip().isdigit():
                st.warning("먼저 문제 번호를 입력하세요.")
            else:
                pdf_path = find_past_exam_pdf(exam_year, exam_type)
                if pdf_path is None:
                    st.warning(
                        f"기출자료 폴더에서 {exam_year}년 {exam_type} 해설 파일을 찾지 못했습니다. "
                        f"프로젝트 폴더 안 '기출자료' 폴더에 파일명을 "
                        f"'{exam_year}_{exam_type}_해설.pdf' 형식으로 넣어 주세요."
                    )
                else:
                    with st.spinner("해설 PDF에서 출제의도와 정답을 추출하고 있습니다..."):
                        try:
                            exam_info = extract_exam_solution_info(
                                pdf_path, question_number
                            )
                            if exam_info is None:
                                st.error(
                                    "문항 자동 분류에 실패했습니다. "
                                    "이 PDF에서 '번호. 출제의도' 패턴을 찾지 못했습니다. "
                                    "참고 내용은 직접 입력해 주세요."
                                )
                            else:
                                if exam_info["intent"]:
                                    st.session_state["ebs_solution_input"] = exam_info["intent"]
                                    st.success(
                                        "출제의도를 가져왔습니다. 아래 참고 내용에서 확인·수정하세요."
                                    )
                                else:
                                    st.warning(
                                        "출제의도를 찾지 못했습니다. 참고 내용을 직접 입력해도 됩니다."
                                    )
                                if exam_info["answer"]:
                                    st.info(
                                        f"PDF 정답표에서 확인한 {question_number}번 정답: "
                                        f"{exam_info['answer']} — 정답 입력란과 대조하세요."
                                    )
                                else:
                                    st.info(
                                        "정답표에서 정답을 찾지 못했습니다. 정답은 직접 입력해 주세요."
                                    )
                        except Exception as exc:
                            st.error(f"PDF 추출 중 오류가 발생했습니다: {exc}")

        ebs_solution = st.text_area(
            "참고 내용 (출제의도·해설 등 — 자동 가져오기 또는 직접 입력)",
            height=100,
            key="ebs_solution_input",
        )

    else:
        exam_year = None
        exam_type = None
        question_number = ""
        ebs_solution = ""
    title = st.text_input(
        "기록 제목",
        placeholder="예: 수학Ⅱ 미분 - 접선의 방정식",
        key="title_input",
    )

    question = st.text_area(
        "문제",
        height=150,
        placeholder="문제의 조건과 질문을 입력하세요.",
        key="question_input",
    )

    student_solution = st.text_area(
        "내 풀이",
        height=220,
        placeholder="실제로 문제를 풀 때 작성한 풀이와 생각의 흐름을 적으세요.",
        key="student_solution_input",
    )

    col1, col2 = st.columns(2)
    with col1:
        correct_answer = st.text_area(
            "정답",
            height=100,
            placeholder="정답 또는 최종 결과",
            key="correct_answer_input",
        )
    with col2:
        ideal_solution = st.text_area(
            "이상적인 풀이 / 참고 풀이",
            height=100,
            placeholder="가능하면 본인 풀이와 비교할 풀이를 입력하세요.",
            key="ideal_solution_input",
        )

    # -----------------------------------------------------
    # 생각 꺼내기 질문 세트 (한 번에 답변 — AI 호출 없음)
    # -----------------------------------------------------
    with st.expander(
        "🤔 생각 꺼내기 질문 세트 (선택) — 머릿속 풀이 과정을 말로 끌어내기",
    ):
        st.caption(
            "아래 자주 나오는 질문에 한 번에 답변하면 답변이 '내 풀이' 끝에 추가되어 AI 분석에 함께 사용됩니다. "
            "모두 답하지 않아도 되고, 이 기능은 AI 호출이 전혀 없어 503 영향을 받지 않습니다."
        )
        for label, qtext in SOCRATIC_QUESTIONS:
            st.text_area(qtext, height=70, key=f"socratic_q_{label}")

        message = st.session_state.pop("socratic_message", None)
        if message:
            if message[0] == "success":
                st.success(message[1])
            else:
                st.warning(message[1])

        st.button(
            "💬 답변을 내 풀이 끝에 추가",
            use_container_width=True,
            on_click=add_socratic_answers,
        )

    with st.expander("오류 유형과 발생 단계 입력 (선택 사항)", expanded=True):
        error_type = st.selectbox(
            "내가 생각하는 오류 유형",
            ERROR_TYPES,
            index=ERROR_TYPES.index("아직 판단하지 못함"),
            key="error_type_input",
        )
        error_step = st.text_area(
            "오류가 발생한 단계",
            height=90,
            placeholder="예: 조건에서 x>0을 확인하지 않고 양변을 제곱했다.",
            key="error_step_input",
        )
        st.caption("먼저 직접 판단해 입력해도 되고, AI 분석 후 추천을 불러와도 됩니다.")

    analyze_col, reset_col = st.columns([3, 1])
    with analyze_col:
        analyze_clicked = st.button(
            "🤖 오답 분석하기",
            type="primary",
            use_container_width=True,
        )
    with reset_col:
        st.button(
            "입력 초기화",
            use_container_width=True,
            on_click=reset_all_inputs,
        )

if analyze_clicked:
    if not question.strip() or not student_solution.strip() or not correct_answer.strip():
        st.warning("문제, 내 풀이, 정답을 모두 입력해야 분석할 수 있습니다.")
    elif uncertain_list and not st.session_state.get("uncertain_verified", False):
        st.warning(
            "사진 판독에서 불확실한 부분이 표시되어 있습니다. "
            "입력란에서 해당 부분을 확인·수정한 뒤, 체크박스에 표시하고 다시 분석하세요."
        )
    else:
        with st.spinner("풀이 과정과 오류 원인을 분석하고 있습니다..."):
            try:
                result = analyze_wrong_answer(
                    question=question,
                    student_solution=student_solution,
                    correct_answer=correct_answer,
                    ideal_solution=ideal_solution,
                    user_error_type=error_type,
                    user_error_step=error_step,
                    problem_type=problem_type,
                    exam_year=exam_year,
                    exam_type=exam_type,
                    question_number=question_number,
                    ebs_solution=ebs_solution,
                )
                if not isinstance(result, dict):
                    raise TypeError(f"예상과 다른 반환 형식입니다: {type(result).__name__}")

                st.session_state["ai_analysis"] = result.get("analysis", "")
                st.session_state["ai_recommended_type"] = result.get("recommended_error_type", "")
                st.session_state["ai_recommended_step"] = result.get("recommended_error_step", "")
                st.session_state["analysis_provider"] = result.get("provider", "Gemini")
                st.success("분석이 완료되었습니다.")
            except Exception as exc:
                st.error(f"AI 분석 중 오류가 발생했습니다: {exc}")

if st.session_state.get("ai_analysis"):
    st.divider()
    st.subheader("AI 분석 결과")
    if st.session_state.get("analysis_provider", "Gemini") != "Gemini":
        st.caption(
            "⚠️ 백업 AI(Groq)로 처리된 분석입니다. 품질이 아쉬우면 시간대를 바꿔 다시 분석해 보세요."
        )
    st.markdown(st.session_state["ai_analysis"])

    st.subheader("AI 추천 오류 유형 및 단계")
    rec_col1, rec_col2 = st.columns(2)
    with rec_col1:
        st.text_input(
            "추천 오류 유형",
            value=st.session_state.get("ai_recommended_type", ""),
            disabled=True,
        )
    with rec_col2:
        st.text_area(
            "추천 오류 발생 단계",
            value=st.session_state.get("ai_recommended_step", ""),
            height=90,
            disabled=True,
        )

    st.button(
        "⬇️ AI 추천을 입력란에 불러오기",
        on_click=apply_ai_recommendation,
        use_container_width=True,
    )
    st.caption("불러온 추천은 기존 입력란에 적용됩니다. 저장 전 직접 수정할 수 있습니다.")

st.divider()
st.subheader("오답 기록 저장")

review_note = st.text_area(
    "나중에 다시 볼 메모",
    placeholder="다음 복습 때 확인할 점, 비슷한 문제에서 주의할 점 등을 적으세요.",
    key="review_note_input",
)

if st.button("💾 현재 오답 기록 저장", type="primary", use_container_width=True):
    if not question.strip() or not student_solution.strip() or not correct_answer.strip():
        st.warning("문제, 내 풀이, 정답을 입력한 뒤 저장하세요.")
    else:
        record_data = {
            "title": title.strip() or question.strip()[:50] or "제목 없는 오답",
            "question": question,
            "student_solution": student_solution,
            "correct_answer": correct_answer,
            "ideal_solution": ideal_solution,
            "error_type": error_type,
            "error_step": error_step,
            "ai_analysis": st.session_state.get("ai_analysis", ""),
            "ai_recommended_type": st.session_state.get("ai_recommended_type", ""),
            "ai_recommended_step": st.session_state.get("ai_recommended_step", ""),
            "review_note": review_note,
            "problem_type": problem_type,
            "exam_year": str(exam_year) if problem_type == "기출" else None,
            "exam_type": exam_type if problem_type == "기출" else None,
            "question_number": question_number if problem_type == "기출" else None,
            "ebs_solution": ebs_solution,
        }
        insert_record(record_data)
        st.success("오답 기록을 저장했습니다.")

# ---------------------------------------------------------
# 기록 관리 / 검색 / 수정 / 삭제
# ---------------------------------------------------------
with tab_records:
    st.subheader("저장된 오답 기록")

    records = fetch_all_records()
    search_text = st.text_input(
        "기록 검색",
        placeholder="제목, 문제, 오류 유형으로 검색",
        key="record_search",
    )

    if search_text.strip():
        query = search_text.lower()
        records = [
            row for row in records
            if query in str(row["title"]).lower()
            or query in str(row["question"]).lower()
            or query in str(row["error_type"]).lower()
        ]

    if not records:
        st.info("검색 결과가 없거나 저장된 기록이 없습니다.")
    else:
        record_options = {
            f'#{row["id"]} | {row["title"]} | {row["created_at"]}': row["id"]
            for row in records
        }
        selected_label = st.selectbox("열어볼 기록 선택", list(record_options.keys()))
        selected_id = record_options[selected_label]
        selected = fetch_record(selected_id)

        if selected:
            st.markdown(f"### {selected['title']}")
            st.caption(f"저장 일시: {selected['created_at']}")
            source_parts = []
            if selected["problem_type"]:
                source_parts.append(f"구분: {selected['problem_type']}")
            if selected["exam_type"]:
                year_text = f"{selected['exam_year']}년 " if selected["exam_year"] else ""
                source_parts.append(f"{year_text}{selected['exam_type']}")
            if selected["question_number"]:
                source_parts.append(f"{selected['question_number']}번")
            if source_parts:
                st.caption("출처: " + " / ".join(source_parts))
            if selected["ebs_solution"]:
                st.markdown("**참고 내용 (출제의도 등)**")
                st.markdown(selected["ebs_solution"])
            with st.expander("문제", expanded=True):
                st.markdown(selected["question"])
            with st.expander("내 풀이", expanded=True):
                st.markdown(selected["student_solution"])
            st.markdown(f"**정답:** {selected['correct_answer']}")
            if selected["ideal_solution"]:
                st.markdown("**참고 풀이**")
                st.markdown(selected["ideal_solution"])
            st.markdown(f"**오류 유형:** {selected['error_type'] or '미입력'}")
            st.markdown(f"**오류 단계:** {selected['error_step'] or '미입력'}")
            if selected["ai_analysis"]:
                st.markdown("### AI 분석")
                st.markdown(selected["ai_analysis"])
            if selected["review_note"]:
                st.markdown("### 복습 메모")
                st.markdown(selected["review_note"])

            st.divider()
            st.subheader("기록 수정")
            with st.form(f"edit_form_{selected_id}"):
                edit_title = st.text_input("제목", value=selected["title"])
                edit_question = st.text_area("문제", value=selected["question"], height=120)
                edit_solution = st.text_area(
                    "내 풀이", value=selected["student_solution"], height=180
                )
                edit_answer = st.text_area("정답", value=selected["correct_answer"])
                edit_ideal = st.text_area(
                    "참고 풀이", value=selected["ideal_solution"] or ""
                )
                edit_problem_type = st.selectbox(
                    "문제 구분",
                    ["기출", "비기출"],
                    index=0 if (selected["problem_type"] or "비기출") == "기출" else 1,
                )
                edit_exam_year = st.text_input(
                    "시험 연도", value=str(selected["exam_year"] or "")
                )
                edit_exam_type = st.text_input(
                    "시험 종류", value=selected["exam_type"] or ""
                )
                edit_question_number = st.text_input(
                    "문제 번호", value=selected["question_number"] or ""
                )
                edit_ebs = st.text_area(
                    "참고 내용 (출제의도 등)", value=selected["ebs_solution"] or ""
                )
                old_type = selected["error_type"] or "아직 판단하지 못함"
                type_index = ERROR_TYPES.index(old_type) if old_type in ERROR_TYPES else 0
                edit_type = st.selectbox("오류 유형", ERROR_TYPES, index=type_index)
                edit_step = st.text_area("오류 단계", value=selected["error_step"] or "")
                edit_analysis = st.text_area(
                    "AI 분석", value=selected["ai_analysis"] or "", height=220
                )
                edit_rec_type = st.text_input(
                    "AI 추천 유형", value=selected["ai_recommended_type"] or ""
                )
                edit_rec_step = st.text_area(
                    "AI 추천 단계", value=selected["ai_recommended_step"] or ""
                )
                edit_note = st.text_area(
                    "복습 메모", value=selected["review_note"] or ""
                )
                save_edit = st.form_submit_button("수정 내용 저장", type="primary")

            if save_edit:
                update_record(
                    selected_id,
                    {
                        "title": edit_title.strip() or "제목 없는 오답",
                        "question": edit_question,
                        "student_solution": edit_solution,
                        "correct_answer": edit_answer,
                        "ideal_solution": edit_ideal,
                        "error_type": edit_type,
                        "error_step": edit_step,
                        "ai_analysis": edit_analysis,
                        "ai_recommended_type": edit_rec_type,
                        "ai_recommended_step": edit_rec_step,
                        "review_note": edit_note,
                        "problem_type": edit_problem_type,
                        "exam_year": edit_exam_year.strip() or None,
                        "exam_type": edit_exam_type.strip() or None,
                        "question_number": edit_question_number.strip() or None,
                        "ebs_solution": edit_ebs,
                    },
                )
                st.success("기록을 수정했습니다.")
                st.rerun()

            if st.button("🗑️ 이 기록 삭제", key=f"delete_{selected_id}"):
                st.session_state[f"confirm_delete_{selected_id}"] = True

            if st.session_state.get(f"confirm_delete_{selected_id}", False):
                st.warning("정말 삭제할까요? 삭제하면 복구할 수 없습니다.")
                confirm_col, cancel_col = st.columns(2)
                with confirm_col:
                    if st.button("삭제 확정", key=f"confirm_{selected_id}", type="primary"):
                        delete_record(selected_id)
                        st.session_state[f"confirm_delete_{selected_id}"] = False
                        st.success("기록을 삭제했습니다.")
                        st.rerun()
                with cancel_col:
                    if st.button("취소", key=f"cancel_{selected_id}"):
                        st.session_state[f"confirm_delete_{selected_id}"] = False
                        st.rerun()

# ---------------------------------------------------------
# 통계
# ---------------------------------------------------------
with tab_stats:
    st.subheader("오답 통계")
    all_records = fetch_all_records()

    total_count = len(all_records)
    ai_count = sum(1 for row in all_records if row["ai_analysis"])
    st.metric("전체 오답 기록", total_count)
    st.metric("AI 분석 완료 기록", ai_count)

    if all_records:
        type_counts = {}
        for row in all_records:
            error = row["error_type"] or "미분류"
            type_counts[error] = type_counts.get(error, 0) + 1

        st.markdown("### 오류 유형별 기록 수")
        st.bar_chart(type_counts)

        st.markdown("### 기출 vs 비기출")
        source_counts = {}
        for row in all_records:
            source = row["problem_type"] or "미분류"
            source_counts[source] = source_counts.get(source, 0) + 1
        st.bar_chart(source_counts)

        st.markdown("### 기출 시험 종류별 기록 수")
        exam_type_counts = {}
        for row in all_records:
            if row["problem_type"] == "기출" and row["exam_type"]:
                exam = row["exam_type"]
                exam_type_counts[exam] = exam_type_counts.get(exam, 0) + 1
        if exam_type_counts:
            st.bar_chart(exam_type_counts)
        else:
            st.info("기출로 저장된 기록이 아직 없습니다.")

        st.markdown("### 최근 기록")
        recent_rows = [
            {
                "ID": row["id"],
                "제목": row["title"],
                "오류 유형": row["error_type"] or "미분류",
                "저장 일시": row["created_at"],
            }
            for row in all_records[:10]
        ]
        st.dataframe(recent_rows, use_container_width=True, hide_index=True)
    else:
        st.info("기록을 저장하면 통계가 표시됩니다.")

st.caption("학습 보조 도구입니다. AI 분석은 오류를 추정할 수 있으므로 최종 판단은 풀이를 검토해 확인하세요.")
