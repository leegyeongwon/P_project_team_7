import os

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-flash")
ANALYSIS_MODEL = os.getenv("ANALYSIS_MODEL", LLM_MODEL)
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

# 청크/구간 처리 설정
SEGMENT_CHARS = int(os.getenv("SEGMENT_CHARS", "14000"))  # 구간 분석 단위(문자)
MAX_SEGMENTS = int(os.getenv("MAX_SEGMENTS", "24"))  # 작품당 최대 구간 수(비용 상한)
ANALYSIS_CONCURRENCY = int(os.getenv("ANALYSIS_CONCURRENCY", "4"))
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "64"))


def database_url() -> str:
    return os.environ["DATABASE_URL"].strip().strip('"').strip("'")
