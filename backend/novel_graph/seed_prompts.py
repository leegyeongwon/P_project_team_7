"""Langfuse에 기본 프롬프트를 등록한다. 이미 있는 프롬프트는 건드리지 않는다.

실행 (/app 기준):
    python -m novel_graph.seed_prompts
    python -m novel_graph.seed_prompts --update   # 코드의 기본값이 바뀐 프롬프트를 새 버전(production)으로 올림

업데이트:
    docker compose의 prompt-seed 서비스가 컨테이너를 올릴 때 자동으로 실행한다 (--update 없이).
    --update는 Langfuse UI에서 고친 production 버전을 코드 기본값으로 바꾸므로, 기본값을 반영하려 할 때만 직접 실행한다.
"""

import sys

from langfuse import get_client

from novel_graph.prompts import DEFAULTS


def _current(lf, name: str):
    """production 버전을 반환한다. 프롬프트가 없으면 None."""
    try:
        return lf.get_prompt(name, label="production", cache_ttl_seconds=0)
    except Exception as e:
        if getattr(e, "status_code", None) == 404 or "not found" in str(e).lower():
            return None  # 프롬프트가 없음 → 새로 만든다
        # 접속 실패 등 다른 오류는 그대로 실패시킨다.
        # (없다고 착각하고 만들면 UI에서 고친 production 버전을 기본값으로 덮어쓰게 됨)
        raise


def main(argv: list[str]) -> int:
    update = "--update" in argv
    lf = get_client()
    for name, d in DEFAULTS.items():
        cur = _current(lf, name)
        if cur is not None:
            same = cur.prompt == d["prompt"] and (cur.config or {}) == d["config"]
            if not update or same:
                print(f"[skip] {name}: 이미 있음 (v{cur.version}{', 기본값과 같음' if same else ''})")
                continue
        p = lf.create_prompt(
            name=name,
            type="text",
            prompt=d["prompt"],
            config=d["config"],
            labels=["production"],
        )
        print(f"[{'update' if cur is not None else 'create'}] {name} -> v{p.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
