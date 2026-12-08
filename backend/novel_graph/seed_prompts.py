"""Langfuse에 기본 프롬프트를 등록한다. 이미 있는 프롬프트는 건드리지 않는다.
   Langfuse에서 기본 프롬프트를 관리할 수 있고, 1분마다 Langfuse에서 프롬프트를 가져오기 때문에 연결만 되어 있으면
   개발자가 아니라 일반 유저도 사용 가능하다

실행:
    docker compose up
    docker exec -it novel_fastapi_backend bash
    cd /app

    ... Langfuse가 켜지기를 기다림 http://localhost:3000 접속가능 해지면...

    python -m novel_graph.seed_prompts

"""

from langfuse import get_client

from novel_graph.prompts import DEFAULTS


def main() -> None:
    lf = get_client()
    for name, d in DEFAULTS.items():
        try:
            lf.get_prompt(name, cache_ttl_seconds=0)
            print(f"[skip] {name}: 이미 있음")
            continue
        except Exception:
            pass 
        lf.create_prompt(
            name=name,
            type="text",
            prompt=d["prompt"],
            config=d["config"],
            labels=["production"],
        )
        print(f"[create] {name}")


if __name__ == "__main__":
    main()