import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://backend:8000")

st.title("소설 AI 어시스턴트")

if "messages" not in st.session_state:
    st.session_state.messages = []


def stream_answer(messages: list[dict]):
    with requests.post(
        f"{API_BASE_URL}/chat", json={"messages": messages}, stream=True, timeout=60
    ) as response:
        response.raise_for_status()
        response.encoding = "utf-8"
        yield from response.iter_content(chunk_size=None, decode_unicode=True)


# 이전 대화 출력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("프롬프트를 입력하세요"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        # write_stream은 스트리밍이 끝나면 전체 텍스트를 반환
        answer = st.write_stream(stream_answer(st.session_state.messages))
    st.session_state.messages.append({"role": "assistant", "content": answer})