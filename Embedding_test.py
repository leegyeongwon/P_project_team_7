import os
import time
from openai import APIConnectionError, APIStatusError, OpenAI

# 1. 컨테이너로 띄운 LiteLLM Proxy 서버 설정
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
# LiteLLM config.yaml에 master_key를 설정했다면 해당 키를 넣고, 없으면 임의 문자열도 가능
LITELLM_API_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-6a8990ad6a4d3e70449f37ad5671733053ada48a72855ee02db49d1821c1ed86")
# config.yaml의 model_list에 등록한 model_name과 일치시켜야 함
MODEL_NAME = os.getenv("LITELLM_EMBEDDING_MODEL", "bge-m3")


def run_embedding_test() -> None:
    client = OpenAI(
        base_url=LITELLM_BASE_URL,
        api_key=LITELLM_API_KEY,
        timeout=30.0,
    )

    sample_chunks = [
        "첫 번째 테스트 청크: pgvector와 HNSW 인덱스를 활용한 문서 검색 파이프라인입니다.",
        "두 번째 테스트 청크: 컨테이너 용량을 줄이기 위해 임베딩을 외부 API로 분리합니다.",
    ]

    print(f"[요청 시작] endpoint={LITELLM_BASE_URL} | model={MODEL_NAME} | texts={len(sample_chunks)}")
    start_time = time.perf_counter()

    try:
        response = client.embeddings.create(
            model=MODEL_NAME,
            input=sample_chunks,
        )
    except APIConnectionError as e:
        print(f"[연결 실패] LiteLLM 컨테이너 포트/네트워크를 확인하세요: {e}")
        return
    except APIStatusError as e:
        print(f"[API 오류] status={e.status_code} | response={e.response.text}")
        return

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    print(f"[응답 성공] 소요 시간={elapsed_ms:.1f} ms | 반환 개수={len(response.data)}")

    for idx, item in enumerate(response.data):
        vec = item.embedding
        preview = [round(x, 4) for x in vec[:5]]
        print(f"  - [{idx}] index={item.index} | 차원={len(vec)} | 앞 5개 값={preview}")

    if response.usage:
        print(
            f"[토큰 사용량] prompt_tokens={response.usage.prompt_tokens} | "
            f"total_tokens={response.usage.total_tokens}"
        )


if __name__ == "__main__":
    run_embedding_test()