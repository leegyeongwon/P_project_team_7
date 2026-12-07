import os
import requests
import streamlit as st

st.set_page_config(page_title="소설 AI 어시스턴트", layout="wide")
API_BASE_URL = os.getenv("API_BASE_URL", "http://backend:8000")
MAX_HISTORY = 10  # 백엔드로 보낼 최근 메시지 수


def gutenberg_cover(work_id: str) -> str:
    # work_id가 Project Gutenberg 책 번호라는 가정
    return f"https://www.gutenberg.org/cache/epub/{work_id}/pub{work_id}.cover.medium.jpg"


def gutenberg_page(work_id: str) -> str:
    return f"https://www.gutenberg.org/cache/epub/{work_id}/pg{work_id}-images.html"


# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if "bookmarks" not in st.session_state:
    st.session_state.bookmarks = {}  # {work_id: work_dict}

# 사이드바: 탐색 필터 및 내 서재
with st.sidebar:
    st.header("추천 조건 필터")
    selected_genres = st.multiselect(
        "선호 장르", ["SF", "판타지", "추리/스릴러", "로맨스", "순수문학", "역사"]
    )

    if st.button("대화 초기화", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.header(f"내 서재 ({len(st.session_state.bookmarks)}권)")
    for w_id, w_info in list(st.session_state.bookmarks.items()):
        c1, c2, c3 = st.columns([4, 2, 2])
        c1.markdown(
            f"""
            <div style="font-size: 18px; line-height: 1.5;">
                • {w_info.get('title', '제목 없음')}
            </div>
            """,
            unsafe_allow_html=True
        )
        if str(w_id).isdigit():
            c2.link_button("보기", gutenberg_page(w_id), help="원문 보기")
        if c3.button("✕", key=f"rm_{w_id}"):
            del st.session_state.bookmarks[w_id]
            st.rerun()


def ask(messages: list[dict], filters: str = "") -> dict:
    *history, last = messages
    # 백엔드 history 포맷에 맞게 content만 추출, 최근 N개만 전송
    clean_history = [
        {"role": m["role"], "content": m["content"]} for m in history[-MAX_HISTORY:]
    ]
    query_text = f"{last['content']} {filters}".strip()

    response = requests.post(
        f"{API_BASE_URL}/graph/ask",
        json={"query": query_text, "history": clean_history},
        timeout=180,
    )
    response.raise_for_status()
    # {"answer": str, "intent": str, "works": [{work_id, title, score, axis_scores}], "citations": []}
    return response.json()


def render_work_cards(works: list[dict], msg_idx: int):
    if not works:
        return
    cols = st.columns(min(len(works), 3))
    for idx, work in enumerate(works):
        w_id = str(work.get("work_id", f"{msg_idx}_{idx}"))
        with cols[idx % 3]:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="
                        height: 180px;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        text-align: center;
                        background-color: #eeeeee;
                        border-radius: 8px;
                        padding: 20px;
                        font-size: 26px;
                        font-weight: bold;
                    ">
                        {work.get('title', '제목 없음')}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                axes = ", ".join(work.get("axis_scores", {}).keys())
                st.caption(f"유사도 {work.get('score', 0):.2f}" + (f" · {axes}" if axes else ""))
                if w_id.isdigit():
                    st.link_button("원문 보기", gutenberg_page(w_id), use_container_width=True)

                # 찜하기 버튼 (key 중복 방지를 위해 msg_idx와 idx 조합)
                is_saved = w_id in st.session_state.bookmarks
                btn_label = "서재에 담김" if is_saved else "🤍 찜하기"
                if st.button(btn_label, key=f"bm_{msg_idx}_{idx}", use_container_width=True):
                    if is_saved:
                        del st.session_state.bookmarks[w_id]
                    else:
                        st.session_state.bookmarks[w_id] = work
                    st.rerun()


st.title("소설 AI 어시스턴트")

# 첫 화면 추천 프롬프트 칩
selected_prompt = None
chips = st.empty()  # 입력이 들어오면 아래에서 비워서 칩이 남아 있지 않게 함
if not st.session_state.messages:
    with chips.container():
        st.markdown("어떤 책을 찾으시나요? 아래 예시를 클릭하거나 직접 입력해 보세요.")
        sample_prompts = [
            "비 오는 날 읽기 좋은 잔잔한 소설 추천해줘",
            "반전이 충격적인 추리 소설 찾고 있어",
            "철학적인 질문을 던지는 SF 소설 알려줘",
            "〈프랑켄슈타인〉과 비슷한 분위기의 고전 소설 추천해줘",
            "잠들기 전 부담 없이 읽기 좋은 짧은 이야기 있을까?",
            "기분 전환하기 좋은 유쾌한 모험 소설 찾아줘",
        ]

        # 3개씩 2줄로 배치
        for row_start in range(0, len(sample_prompts), 3):
            row_prompts = sample_prompts[row_start : row_start + 3]
            p_cols = st.columns(len(row_prompts))
            for i, sp in enumerate(row_prompts):
                if p_cols[i].button(sp, use_container_width=True):
                    selected_prompt = sp

# 이전 대화 및 도서 카드 렌더링
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("works"):
            render_work_cards(msg["works"], msg_idx=i)

# 입력 처리 (채팅창 입력 또는 추천 버튼 클릭)
prompt = st.chat_input("프롬프트를 입력하세요") or selected_prompt

if prompt:
    chips.empty()  # 대화가 시작되면 추천 칩 제거
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # 사이드바 필터 문자열 조합
    filter_str = f"[필터 조건: 장르: {', '.join(selected_genres)}]" if selected_genres else ""

    with st.chat_message("assistant"):
        try:
            with st.spinner("취향에 맞는 소설을 찾는 중..."):
                res = ask(st.session_state.messages, filters=filter_str)
        except requests.RequestException:
            # 실패 시 user 메시지를 되돌려 history 역할 순서가 꼬이지 않게 함
            st.session_state.messages.pop()
            st.error("서버 응답에 실패했어요. 잠시 후 다시 시도해 주세요.")
            st.stop()

        answer = res.get("answer", "")
        works = res.get("works", [])

        st.write(answer)
        if works:
            render_work_cards(works, msg_idx=len(st.session_state.messages))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "works": works,
    })