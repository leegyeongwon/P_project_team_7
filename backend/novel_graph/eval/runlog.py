"""평가 실행 조건 기록: 모델, 임베딩, 청크 크기, top-k, 프롬프트 해시·버전·config."""
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from .. import analysis, config, nodes, prompts


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()[:12]


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, cwd=Path(__file__).parent
        )
        return out.stdout.strip() or None
    except Exception:
        return None


async def chunk_stats(repo) -> dict[str, Any]:
    ids = await repo.list_work_ids()
    sizes = [len(c.text) for wid in ids for c in await repo.get_chunks(wid)]
    return {
        "works": len(ids),
        "chunks": len(sizes),
        "chunk_chars_mean": round(sum(sizes) / len(sizes), 1) if sizes else None,
        "chunk_chars_max": max(sizes) if sizes else None,
    }


async def _prompt_meta(name: str) -> dict[str, Any]:
    """실행에 쓰인 프롬프트(Langfuse 버전 또는 기본값)의 해시와 config."""
    p = await prompts.load(name)
    return {"hash": _h(p.text), "version": p.version, "config": p.config}


async def build_run_meta(repo, command: str, params: Optional[dict] = None) -> dict[str, Any]:
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": command,
        "params": params or {},
        "git_commit": _git_commit(),
        "models": {
            "llm": config.LLM_MODEL,
            "analysis": config.ANALYSIS_MODEL,
            "embedding": config.EMBED_MODEL,
            "embedding_dim": config.EMBED_DIM,
        },
        "top_k": nodes.TOP_K,
        "data": await chunk_stats(repo),
        "prompts": {
            "router": await _prompt_meta(prompts.ROUTER),
            "general": await _prompt_meta(prompts.GENERAL),
            "grounded": await _prompt_meta(prompts.GROUNDED),
            "explain": await _prompt_meta(prompts.EXPLAIN),
            "segment": _h(analysis.SEGMENT_SYSTEM),
            "synthesis": _h(analysis.SYNTH_SYSTEM),
        },
    }


def append_log(path: str, meta: dict, result: dict) -> None:
    """결과 요약(세부 답변 제외)을 JSON Lines로 누적한다."""
    slim = {k: ({kk: vv for kk, vv in v.items() if kk != "details"} if isinstance(v, dict) else v) for k, v in result.items()}
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps({"meta": meta, "result": slim}, ensure_ascii=False) + "\n")
