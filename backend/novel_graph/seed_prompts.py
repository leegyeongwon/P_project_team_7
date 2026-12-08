"""Langfuse에 기본 프롬프트를 등록한다. 이미 있는 프롬프트는 건드리지 않는다.

실행 (/app 기준):
    python -m novel_graph.seed_prompts

업데이트:
    docker compose의 prompt-seed 서비스가 컨테이너를 올릴 때 자동으로 실행한다.
"""

import sys

from langfuse import get_client

from novel_graph.prompts import DEFAULTS


def _exists(lf, name: str) -> bool:
    try:
        lf.get_prompt(name, cache_ttl_seconds=0)
        return True
    except Exception as e:
        if getattr(e, "status_code", None) == 404:
            return False  # 프롬프트가 없음 → 새로 만든다
        # 접속 실패 등 다른 오류는 그대로 실패시킨다.
        # (없다고 착각하고 만들면 UI에서 고친 production 버전을 기본값으로 덮어쓰게 됨)
        raise


def main() -> int:
    lf = get_client()
    for name, d in DEFAULTS.items():
        if _exists(lf, name):
            print(f"[skip] {name}: 이미 있음")
            continue
        lf.create_prompt(
            name=name,
            type="text",
            prompt=d["prompt"],
            config=d["config"],
            labels=["production"],
        )
        print(f"[create] {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())