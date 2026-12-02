import os

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-flash")
ANALYSIS_MODEL = os.getenv("ANALYSIS_MODEL", LLM_MODEL)
<<<<<<< HEAD
# 임베딩은 LiteLLM의 bge-m3(OpenRouter 경유, 1024차원). Embedding_test.py와 같은 환경변수를 쓴다.
EMBED_MODEL = os.getenv("EMBED_MODEL") or os.getenv("LITELLM_EMBEDDING_MODEL", "bge-m3")
=======
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding")
>>>>>>> 66541e9 (Default to Gemini and fall back to available OpenAI/Anthropic keys)


def _csv(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


# 기본 모델의 API 키가 없거나 잘못되었을 때 순서대로 시도할 모델 (LiteLLM model_name)
LLM_FALLBACKS = _csv("LLM_FALLBACKS", "gpt,claude-haiku")
EMBED_FALLBACKS = _csv("EMBED_FALLBACKS", "")  # config.yaml에 임베딩 모델이 bge-m3 하나뿐이라 기본 폴백 없음
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))  # DB 컬럼 vector(1024)와 일치해야 함

# 청크/구간 처리 설정
SEGMENT_CHARS = int(os.getenv("SEGMENT_CHARS", "14000"))  # 구간 분석 단위(문자)
MAX_SEGMENTS = int(os.getenv("MAX_SEGMENTS", "24"))  # 작품당 최대 구간 수(비용 상한)
ANALYSIS_CONCURRENCY = int(os.getenv("ANALYSIS_CONCURRENCY", "4"))
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "64"))


def database_url() -> str:
    return os.environ["DATABASE_URL"].strip().strip('"').strip("'")
