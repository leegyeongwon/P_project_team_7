import base64
import hashlib
import html
import os
from pathlib import Path
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="소설 AI 어시스턴트", layout="wide")
API_BASE_URL = os.getenv("API_BASE_URL", "http://backend:8000")
MAX_HISTORY = 10  # 백엔드로 보낼 최근 메시지 수
BANNER_IMAGE_PATH = os.getenv("BANNER_IMAGE_PATH", "images/book.png")


@st.cache_data(show_spinner=False)
def load_image_base64(image_path: str) -> str | None:
    path = Path(image_path)
    if not path.is_file():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def render_top_half_scroll_banner(
    image_path: str,
    height_px: int = 180,
    opacity: float = 0.35,
):
    """페이지 최상단에 배치해 스크롤 시 본문과 함께 위로 올라가며 사라지는 상단 반투명 배너."""
    b64 = load_image_base64(image_path)
    if not b64:
        return

    # 일반 문서 흐름(relative)으로 배치해 fixed 배경과 달리 스크롤 시 함께 올라감
    st.markdown(
        f"""
        <div style="
            position: relative;
            width: 100%;
            height: {height_px}px;
            overflow: hidden;
            border-radius: 12px;
            margin-bottom: 18px;
        ">
            <div style="
                position: absolute;
                inset: 0;
                background-image: url('data:image/jpeg;base64,{b64}');
                background-size: cover;
                background-position: top center;
                background-repeat: no-repeat;
                opacity: {opacity};
                pointer-events: none;
            "></div>
            <div style="
                position: relative;
                z-index: 1;
                height: 100%;
                display: flex;
                align-items: flex-end;
                padding: 16px 22px;
                background: linear-gradient(
                    to bottom,
                    rgba(18, 18, 22, 0.08) 0%,
                    rgba(18, 18, 22, 0.72) 100%
                );
                color: #FAF7F0;
            ">
                <div>
                    <div style="font-size: 20px; font-weight: 700; letter-spacing: -0.01em;">
                        소설 AI 어시스턴트
                    </div>
                    <div style="font-size: 13px; opacity: 0.85; margin-top: 2px;">
                        분위기와 취향으로 찾는 고전·창작 소설 아카이브
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def gutenberg_page(work_id: str) -> str:
    return f"https://www.gutenberg.org/cache/epub/{work_id}/pg{work_id}-images.html"


def cover_style(key: str) -> dict:
    """책 제목/ID 해시를 기반으로 클래식 양장본 느낌의 색상 조합을 생성"""
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 360
    return {
        "bg": f"linear-gradient(135deg, hsl({h}, 42%, 34%) 0%, hsl({(h + 25) % 360}, 48%, 22%) 100%)",
        "accent": f"hsl({(h + 40) % 360}, 65%, 78%)",
    }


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
    if not st.session_state.bookmarks:
        st.info("아직 찜한 소설이 없어요.")
    else:
        for w_id, w_info in list(st.session_state.bookmarks.items()):
            c1, c2, c3 = st.columns([4, 2, 2])
            c1.markdown(
                f"""
                <div style="font-size: 15px; line-height: 1.45;">
                    • {html.escape(str(w_info.get('title', '제목 없음')))}
                </div>
                """,
                unsafe_allow_html=True,
            )
            if str(w_id).isdigit():
                c2.link_button("보기", gutenberg_page(w_id), help="원문 보기")
            if c3.button("✕", key=f"rm_{w_id}"):
                del st.session_state.bookmarks[w_id]
                st.rerun()


def ask(messages: list[dict], filters: str = "") -> dict:
    *history, last = messages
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
    return response.json()





def enable_horizontal_wheel_scroll(shelf_id: str = "book-shelf"):
    """가로 스크롤 영역 위에서 마우스 세로 휠을 돌리면 가로로 부드럽게 이동시킵니다."""
    components.html(
        f"""
        <script>
        (function() {{
            const parentDoc = window.parent.document;

            function attachWheelHandler() {{
                const marker = parentDoc.getElementById("{shelf_id}");
                if (!marker) return false;
                const shelf = marker.closest('[data-testid="stHorizontalBlock"]');
                if (!shelf) return false;
                if (shelf.dataset.wheelBound === "true") return true;

                shelf.dataset.wheelBound = "true";
                shelf.addEventListener("wheel", function(e) {{
                    if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {{
                        e.preventDefault();
                        shelf.scrollBy({{
                            left: e.deltaY * 1.2,
                            behavior: "smooth"
                        }});
                    }}
                }}, {{ passive: false }});
                return true;
            }}

            if (!attachWheelHandler()) {{
                const observer = new MutationObserver(() => {{
                    if (attachWheelHandler()) {{
                        observer.disconnect();
                    }}
                }});
                observer.observe(parentDoc.body, {{ childList: true, subtree: true }});
            }}
        }})();
        </script>
        """,
        height=0,
    )


def render_book_shelf_styles(shelf_id: str = "book-shelf", card_width: int = 195):
    """세로형 책 카드 크기와 가로 책장 스크롤 스타일을 적용합니다."""
    st.markdown(
        f"""
        <style>
        /* 가로 책장 컨테이너 */
        div[data-testid="stHorizontalBlock"]:has(#{shelf_id}) {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            overflow-x: auto !important;
            overflow-y: hidden !important;
            gap: 16px !important;
            padding: 6px 4px 14px 4px !important;
            scroll-behavior: smooth !important;
            scrollbar-width: thin;
        }}

        /* 각 책 컬럼 고정 폭 */
        div[data-testid="stHorizontalBlock"]:has(#{shelf_id}) > div[data-testid="column"] {{
            flex: 0 0 {card_width}px !important;
            width: {card_width}px !important;
            min-width: {card_width}px !important;
            max-width: {card_width}px !important;
        }}

        /* 카드 내부 세로 높이 균일화 */
        div[data-testid="stHorizontalBlock"]:has(#{shelf_id}) div[data-testid="stVerticalBlockBorderWrapper"] {{
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            padding: 12px !important;
            border-radius: 10px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_work_cards(works: list[dict], msg_idx: int):
    if not works:
        return

    shelf_id = f"book-shelf-{msg_idx}"
    render_book_shelf_styles(shelf_id=shelf_id, card_width=195)

    cols = st.columns(len(works))
    for idx, (col, work) in enumerate(zip(cols, works)):
        w_id = str(work.get("work_id", f"{msg_idx}_{idx}"))
        with col:
            with st.container(border=True):
                title = work.get("title", "제목 없음")
                safe_title = html.escape(title)
                color_key = str(work.get("work_id") or title)
                style = cover_style(color_key)
                edition_label = (
                    f"ARCHIVE NO. {html.escape(w_id)}"
                    if w_id.isdigit()
                    else "RECOMMENDED EDITION"
                )

                spine_bg = (
                    "linear-gradient(90deg, rgba(0,0,0,0.45) 0%, "
                    "rgba(255,255,255,0.14) 55%, rgba(0,0,0,0.32) 85%, "
                    "rgba(255,255,255,0.08) 100%)"
                )

                # 첫 번째 카드의 표지 div 안쪽에 마커 id를 심어 해당 가로 행을 CSS/JS가 찾게 함
                # (별도 st.markdown이나 표지 앞에 두면 빈 <p>가 생겨 여백이 늘어남)
                marker = (
                    f'<span id="{shelf_id}" style="position:absolute;width:0;height:0;overflow:hidden;"></span>'
                    if idx == 0
                    else ""
                )

                # 양장본 비율
                cover_html = (
                    f'<div style="position:relative;height:285px;background:{style["bg"]};'
                    f"border-radius:3px 10px 10px 3px;"
                    f"box-shadow:0 10px 20px rgba(0,0,0,0.24),inset 0 1px 1px rgba(255,255,255,0.25);"
                    f"overflow:hidden;margin-bottom:10px;display:flex;flex-direction:column;"
                    f"justify-content:space-between;padding:14px 12px 14px 22px;"
                    f'font-family:Georgia,\'Noto Serif KR\',\'Nanum Myeongjo\',serif;">'
                    f"{marker}"
                    f'<div style="position:absolute;top:0;left:0;bottom:0;width:14px;'
                    f'background:{spine_bg};border-right:1px solid rgba(0,0,0,0.35);"></div>'
                    f'<div style="position:absolute;top:9px;right:9px;bottom:9px;left:20px;'
                    f"border:1px solid rgba(255,255,255,0.28);border-radius:2px 6px 6px 2px;"
                    f'pointer-events:none;"></div>'
                    f'<div style="font-size:9px;letter-spacing:1.4px;color:{style["accent"]};'
                    f"opacity:0.88;text-align:center;font-family:sans-serif;font-weight:600;"
                    f'z-index:1;">{edition_label}</div>'
                    f'<div style="display:flex;align-items:center;justify-content:center;'
                    f"text-align:center;color:#FAF7F0;font-size:16px;font-weight:700;"
                    f"line-height:1.38;word-break:keep-all;padding:0 4px;"
                    f'text-shadow:0 2px 6px rgba(0,0,0,0.48);z-index:1;">{safe_title}</div>'
                    f'<div style="display:flex;flex-direction:column;align-items:center;'
                    f'gap:4px;z-index:1;">'
                    f'<div style="width:30px;height:1.5px;background:{style["accent"]};'
                    f'opacity:0.7;"></div>'
                    f'<div style="font-size:8px;letter-spacing:1.8px;'
                    f'color:rgba(255,255,255,0.65);font-family:sans-serif;">'
                    f"NOVEL COLLECTION</div></div></div>"
                )

                st.markdown(cover_html, unsafe_allow_html=True)

                axes = ", ".join(work.get("axis_scores", {}).keys())
                st.caption(f"유사도 {work.get('score', 0):.2f}" + (f" · {axes}" if axes else ""))

                if w_id.isdigit():
                    st.link_button("원문 보기", gutenberg_page(w_id), use_container_width=True)
                else:
                    st.button("원문 없음", key=f"no_src_{msg_idx}_{idx}", disabled=True, use_container_width=True)

                is_saved = w_id in st.session_state.bookmarks
                btn_label = "❤️ 찜하기" if is_saved else "🤍 찜하기"
                if st.button(btn_label, key=f"bm_{msg_idx}_{idx}", use_container_width=True):
                    if is_saved:
                        del st.session_state.bookmarks[w_id]
                    else:
                        st.session_state.bookmarks[w_id] = work
                    st.rerun()

    enable_horizontal_wheel_scroll(shelf_id=shelf_id)


# 메인 화면 상단: 스크롤 시 본문과 함께 위로 올라가는 반투명 배너
render_top_half_scroll_banner(BANNER_IMAGE_PATH, height_px=180, opacity=0.35)

# 첫 화면 추천 프롬프트 칩
selected_prompt = None
chips = st.empty()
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
    chips.empty()
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    filter_str = f"[필터 조건: 장르: {', '.join(selected_genres)}]" if selected_genres else ""

    with st.chat_message("assistant"):
        try:
            with st.status("소설 추천 파이프라인 실행 중...", expanded=True) as status:
                st.write("질문 의도 및 장르 필터 확인 중...")
                st.write("작품 유사도 및 취향 축 매칭 검색 중...")
                res = ask(st.session_state.messages, filters=filter_str)
                st.write("추천 도서 카드 및 답변 구성 완료!")
                status.update(label="추천 완료", state="complete", expanded=False)
        except requests.RequestException:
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