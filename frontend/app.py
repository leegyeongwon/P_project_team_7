import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://backend:8000")

st.title("소설 AI 어시스턴트")

if "messages" not in st.session_state:
    st.session_state.messages = []


def ask(messages: list[dict]) -> str:
    # /graph/ask: 마지막 메시지는 query, 이전 대화는 history
    *history, last = messages
    response = requests.post(
        f"{API_BASE_URL}/graph/ask",
        json={"query": last["content"], "history": history},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["answer"]


# 이전 대화 출력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("프롬프트를 입력하세요"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("답변 생성 중..."):
            answer = ask(st.session_state.messages)
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})