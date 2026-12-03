import asyncio
from types import SimpleNamespace

import pytest

from novel_graph import embeddings, llm


class AuthenticationError(Exception):
    pass


class FakeClient:
    """키가 있는 모델만 성공하는 가짜 LiteLLM 클라이언트."""

    def __init__(self, working: set[str]):
        self.working = working
        self.calls: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.embeddings = SimpleNamespace(create=self._embed)

    async def _chat(self, model, messages, **kw):
        self.calls.append(model)
        if model not in self.working:
            raise AuthenticationError(f"litellm.AuthenticationError: invalid x-api-key for {model}")
        msg = SimpleNamespace(content=f"ok:{model}")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    async def _embed(self, model, input, **kw):
        self.calls.append(model)
        if model not in self.working:
            raise AuthenticationError("Incorrect API key provided")
        data = [SimpleNamespace(index=i, embedding=[1.0, 0.0]) for i, _ in enumerate(input)]
        return SimpleNamespace(data=data)


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    llm._unusable.clear()
    real_sleep = asyncio.sleep

    async def fast_sleep(_delay):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    yield
    llm._unusable.clear()


def use(monkeypatch, working):
    fake = FakeClient(working)
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    return fake


def test_auth_error_detection():
    assert llm.is_auth_error(AuthenticationError("x"))
    assert llm.is_auth_error(RuntimeError("litellm.AuthenticationError: bad"))
    assert llm.is_auth_error(RuntimeError("API key not valid. Please pass a valid API key."))
    assert not llm.is_auth_error(RuntimeError("Request timed out."))
    assert not llm.is_auth_error(RuntimeError("429 rate limit"))


def test_default_model_used_when_key_works(monkeypatch):
    fake = use(monkeypatch, {"gemini-flash", "gpt"})
    assert asyncio.run(llm.chat_text("s", "u")) == "ok:gemini-flash"
    assert fake.calls == ["gemini-flash"]


def test_falls_back_to_available_key(monkeypatch):
    fake = use(monkeypatch, {"claude-haiku"})
    assert asyncio.run(llm.chat_text("s", "u")) == "ok:claude-haiku"
    assert fake.calls == ["gemini-flash", "gpt", "claude-haiku"]
    # 실패한 모델은 다음 호출부터 다시 시도하지 않는다
    asyncio.run(llm.chat_text("s", "u"))
    assert fake.calls[3:] == ["claude-haiku"]


def test_explicit_model_is_tried_first(monkeypatch):
    fake = use(monkeypatch, {"gpt", "gemini-flash"})
    assert asyncio.run(llm.chat_text("s", "u", model="gpt")) == "ok:gpt"
    assert fake.calls == ["gpt"]


def test_no_usable_model_raises_clear_error(monkeypatch):
    use(monkeypatch, set())
    with pytest.raises(RuntimeError, match="API 키"):
        asyncio.run(llm.chat_text("s", "u"))


def test_non_auth_error_is_not_swallowed_by_fallback(monkeypatch):
    class Boom(FakeClient):
        async def _chat(self, model, messages, **kw):
            self.calls.append(model)
            raise ValueError("bad request")

    fake = Boom(set())
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    with pytest.raises(RuntimeError, match="LLM 호출 실패"):
        asyncio.run(llm.chat_text("s", "u"))
    assert set(fake.calls) == {"gemini-flash"}  # 키 오류가 아니면 다른 모델로 넘어가지 않음


def test_embedding_falls_back_when_configured(monkeypatch):
    fake = use(monkeypatch, {"other-embedding"})
    emb = embeddings.LiteLLMEmbedder(dim=2, model="bge-m3", fallbacks=["other-embedding"])
    out = asyncio.run(emb.embed(["a", "b"]))
    assert out == [[1.0, 0.0], [1.0, 0.0]]
    assert fake.calls == ["bge-m3", "other-embedding"]
    assert emb.model == "other-embedding"


def test_embedding_default_is_bge_m3_1024():
    emb = embeddings.LiteLLMEmbedder()
    assert emb.model == "bge-m3"
    assert emb.dim == 1024
    assert emb.fallbacks == []


def test_embedding_uses_default_when_available(monkeypatch):
    fake = use(monkeypatch, {"bge-m3"})
    emb = embeddings.LiteLLMEmbedder(dim=2)
    asyncio.run(emb.embed(["a"]))
    assert fake.calls == ["bge-m3"]


def test_embedding_does_not_send_dimensions(monkeypatch):
    fake = use(monkeypatch, {"bge-m3"})
    seen = {}
    orig = fake._embed

    async def spy(model, input, **kw):
        seen.update(kw)
        return await orig(model, input, **kw)

    fake.embeddings = SimpleNamespace(create=spy)
    asyncio.run(embeddings.LiteLLMEmbedder(dim=2).embed(["a"]))
    assert "dimensions" not in seen


def test_embedding_dimension_mismatch_raises(monkeypatch):
    use(monkeypatch, {"bge-m3"})  # 가짜 클라이언트는 2차원 벡터를 돌려줌
    with pytest.raises(RuntimeError, match="차원 불일치"):
        asyncio.run(embeddings.LiteLLMEmbedder(dim=1024).embed(["a"]))


def test_gemini_embedding_batches_respect_token_limit(monkeypatch):
    monkeypatch.delenv("EMBED_TPM", raising=False)
    emb = embeddings.LiteLLMEmbedder(dim=2, model="gemini-embedding")
    texts = ["x" * 4000] * 64  # 청크당 약 1333 토큰으로 추정 → 25000 토큰 한도 안에서 나눠 보냄
    groups = emb._groups(texts, emb._tpm())
    assert len(groups) > 1
    assert all(sum(emb._est_tokens(t) for t in g) <= 25000 for g in groups)
    assert sum(len(g) for g in groups) == 64


def test_non_gemini_embedding_is_not_throttled(monkeypatch):
    monkeypatch.delenv("EMBED_TPM", raising=False)
    emb = embeddings.LiteLLMEmbedder(dim=2, model="bge-m3")
    assert emb._tpm() == 0
    assert len(emb._groups(["x" * 4000] * 64, 0)) == 1
