# novel_graph (LangGraph 질의응답·분석 파이프라인)

소설의 문체·내용·서사 유사도 추천, 조건 검색, 원문 근거 질의응답을 처리하는 LangGraph 모듈입니다.
FastAPI에 `POST /graph/ask`로 연결되어 있고, LLM과 임베딩은 LiteLLM 게이트웨이를 거쳐 호출합니다.

## 안내
0. `git pull` 후 이 브랜치(또는 머지된 main)를 받습니다.
1. 루트의 `.env`에 API 키를 채웁니다 (`.env.example` 참고). **Gemini 키 하나면 충분합니다** (채팅·임베딩 기본값이 모두 Gemini).
   - `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`는 가지고 있을 때만 넣으면 됩니다.
   - 특정 모델을 우선 쓰고 싶으면 `docker-compose.yml`의 backend `environment`에 `LLM_MODEL`, `EMBED_MODEL`, `LLM_FALLBACKS`, `EMBED_FALLBACKS`를 지정합니다. 값은 `litellm/config.yaml`의 `model_name`입니다.
2. `.env`를 바꿨다면 컨테이너를 다시 만듭니다: `docker compose up -d --force-recreate litellm backend`
3. 모델 설정은 `litellm/config.yaml`에 들어 있습니다 (채팅: `gemini-flash`, `gemini-lite`, `gpt`, `gpt-mini`, `claude-haiku`, `claude-sonnet` / 임베딩: `bge-m3`, OpenRouter 경유라 `.env`에 `OPENROUTER_API_KEY` 필요). 벡터 차원은 bge-m3에 맞춰 1024로 고정되어 있습니다(`EMBED_DIM`). 호출 방식은 루트의 `Embedding_test.py`와 같습니다. 같은 DB 안에서는 한 가지 임베딩 모델로 만든 벡터만 쓰세요. 모델을 바꿨다면 작품을 다시 분석해야 합니다.
4. `docker compose up -d --build backend` 로 백엔드를 실행합니다 (의존성이 늘었으므로 build가 필요합니다).
5. http://localhost:8000/docs 에서 `POST /graph/ask`를 테스트합니다.

DB 테이블(`ng_works`, `ng_chunks`, `ng_analysis`, `ng_features`, `ng_ratings`)은 `schema.sql` 하나로 정의합니다. DB 컨테이너를 처음 만들 때 `db/init.sql`과 함께 자동 실행되고, 백엔드 첫 호출 때도 한 번 더 확인합니다(`IF NOT EXISTS`). 데이터 적재는 `backend/dataset/README.md`를 보세요.

무료 Gemini 키는 호출 한도 때문에 느릴 수 있습니다. 작품 분석(임베딩 포함)은 작품당 수 분, 근거 질의 응답은 1분 안팎이 걸릴 수 있고, 채팅 일일 한도를 넘으면 429 오류가 납니다. 작품 수가 많으면 `MAX_SEGMENTS`를 줄이거나 유료 키를 쓰세요.

## 질문하기
```bash
curl -s localhost:8000/graph/ask -H "Content-Type: application/json" \
  -d '{"query": "Frankenstein과 비슷한 작품 추천해줘"}'
```
응답: `answer`(답변), `intent`(분기), `works`(추천·검색 결과와 축별 점수), `citations`(근거 작품ID·청크ID·원문 위치·인용문).
`history`에 이전 대화(`[{"role":"user","content":"..."}]`)를 넘기면 후속 질문을 처리합니다.

| 의도 | 예시 질문 |
|---|---|
| 다차원 추천 | "Pride and Prejudice와 문체가 비슷한 책 알려줘" |
| 설명 기반 추천 | "해적과 보물찾기가 나오는 바다 모험 소설 추천해줘" (기준 작품 없이 소재·줄거리 설명으로 내용·서사 축 비교) |
| 간단 검색 | "평점 높은 소설 5개 보여줘" |
| 근거 질의 | "Hamlet은 유령의 말이 사실인지 어떻게 확인해?" |
| 일반 문답 | "Moby-Dick은 누가 썼어?" |
| 여러 작품 | "Frankenstein과 Carmilla를 둘 다 좋아했는데 비슷한 책 추천해줘" (기준 작품 여러 개), "Treasure Island와 Moby-Dick에서 바다는 어떻게 그려져?" |
| 모호한 질문 | 의도를 확신하지 못하면 되묻습니다 |

근거 질의는 인용문이 해당 청크 원문에 실제로 있는지 검증하고, 검증된 주장만으로 답변을 만듭니다. 근거가 없으면 "확인할 수 없습니다"로 답합니다.

질문에 작품이 여러 개 나오면 Router가 모두 `titles`에 담고, 작품마다 노드를 나눠 병렬로 실행한 뒤 합칩니다.
- 추천: 기준 작품마다 축별 유사도를 구해 평균 내고, 기준 작품들은 모두 결과에서 뺍니다.
- 근거 질의: 작품마다 따로 청크를 회수합니다(작품 필터로 다른 작품이 섞이지 않음). 전체 청크 수 `chunk_k`를 작품 수로 나누되 작품당 최소 2개입니다. Router가 원문 검색용 영어 질의(`search_query`)를 질문의 번역이 아니라 답이 나오는 장면을 그 소설의 문장처럼 쓴 1~2문장으로 만들어 영어 원문과 비교합니다. 같은 작품 안에서 키워드(BM25) 검색 순위도 구해 벡터 검색 순위와 합칩니다(Reciprocal Rank Fusion, `lexical.py`). 인물 이름·장소처럼 드문 단어가 맞는 청크를 놓치지 않기 위해서입니다.
- 일반 문답: 작품마다 정보를 모아 함께 넘깁니다. 작품 정보에는 서사·내용·분위기·문체 설명 글(`ng_analysis`의 `*_description`)이 들어가므로, "A를 읽었는데 B를 추천한 이유?" 같은 비교 질문은 이 설명에서 닮은 점을 짚어 답합니다.
- 찾지 못한 제목은 버리지 않고 답변 앞에 알립니다. 응답의 `base_works`(찾은 작품), `missing_titles`(찾지 못한 제목)로도 확인할 수 있습니다.

## 작품 적재와 분석
작품과 청크를 저장소에 넣은 뒤 분석 그래프를 실행하면 작품별 문체 통계, 내용·서사 서술 벡터, 청크 임베딩이 저장됩니다.
아래를 `backend/ingest_example.py`로 저장하고 `docker compose exec backend python ingest_example.py`로 실행하세요.

```python
import asyncio
from novel_graph.analysis import analyze_works, build_analysis_graph
from novel_graph.embeddings import LiteLLMEmbedder
from novel_graph.postgres_repo import PostgresRepository, init_schema
from novel_graph.repository import Chunk, Work


async def main():
    init_schema()
    emb = LiteLLMEmbedder()
    repo = PostgresRepository(embedder=emb)
    chunks = [Chunk("42671", "42671-0", 0, "청크 본문...", 0, 4000)]  # (work_id, chunk_id, seq, text, start, end)
    await repo.upsert_work(Work("42671", "Pride and Prejudice", "Jane Austen"), chunks)
    await repo.load_ratings([("user1", "42671", 5)])  # (user_id, work_id, rating), 평점이 있을 때만
    graph = build_analysis_graph(repo, emb, cache_dir="/app/cache")
    print(await analyze_works(graph, ["42671"], concurrency=2))  # 성공이면 None, 실패면 오류 메시지


asyncio.run(main())
```
- 구간 분석 결과는 `cache_dir`에 저장되어 중단 후 다시 실행하면 이어서 진행합니다. 캐시 키에 구간 텍스트 해시가 들어 있어 청크가 바뀌면 자동으로 다시 분석합니다.
- 인물은 이름이 정확히 같을 때만 병합합니다. 별칭이 불확실하면 합치지 않습니다.
- 분석 LLM 호출이 많으므로 작품 수가 많으면 `MAX_SEGMENTS`(작품당 분석 구간 수, 기본 24)와 `ANALYSIS_CONCURRENCY`로 비용과 속도를 조절하세요.

## 추천 점수
축(문체·내용·서사)마다 기준 작품과 후보의 코사인 유사도 s를 구한 뒤, **전체 작품 쌍 기준으로 0~1에 맞춰** 가중 평균합니다.

`축 점수 = clip((s − L) / (H − L), 0, 1)`, `S = Σ w·축 점수`

- L·H는 그 축에서 160편의 모든 작품 쌍 유사도 분포의 하위 1%·상위 1% 값입니다(`scoring.axis_pair_ranges`, 서버가 처음 추천할 때 한 번 계산). 축 점수 1은 "이 데이터셋에서 가장 닮은 작품 쌍들만큼 닮음", 0은 "가장 동떨어진 쌍 수준"입니다.
- 축마다 유사도 분포가 달라(문체 통계는 −1~1로 넓게 퍼지고, 임베딩은 관계없는 작품끼리도 0.4~0.5가 나와 0.4~0.9에 몰림) `(s+1)/2`를 그대로 더하면 문체가 순위를 좌우하고 모든 작품이 0.7~0.9로 보입니다. 각 축을 자기 분포로 맞추면 축끼리 비중이 같아지고 점수 차이가 드러납니다.
- 예: Frankenstein 상위 5편 0.66~0.76, Pride and Prejudice 1위(Sense and Sensibility) 0.99.
- 평점 동시출현 정답 nDCG@5(기준 156편): 0.492. 이전 방식(후보 안 z-표준화 합, 종합 점수는 표준정규 누적분포라 상위 작품이 늘 0.9 이상)은 0.484, Baseline A 0.445.
- 작품 쌍 기준을 구할 수 없으면(특징 데이터가 2편 이하 등) 이전 방식으로 점수를 매깁니다.

가중치는 0 이상이고 합이 1이며 기본은 동일 가중치입니다. 값이 없는 축은 빼고 나머지로 다시 정규화하며, 기준 작품 자신은 결과에서 제외합니다.
문체 벡터는 두 부분입니다: 문장 길이 분포·대화 비율·어휘 다양성 등 8개 통계와, 최빈 기능어 30개(the, and, of …)의 상대빈도(문체 계량학의 Burrows' Delta 계열 특징). 각 부분을 작품 전체 평균·표준편차로 표준화해 코사인 유사도를 구하고, 두 유사도를 같은 비중으로 평균합니다.
기준 작품 없이 설명으로 추천하는 경우(평가의 텍스트 질의도 같음)는 질의 임베딩을 작품의 내용·서사 서술 벡터, 원문 청크 평균 벡터와 각각 비교해 표준화한 뒤 결합합니다(`TEXT_CHUNK_WEIGHT`). 설명으로는 문체를 비교할 수 없어 내용·서사 축만 씁니다. 질의와 작품의 유사도는 작품 쌍 분포와 척도가 달라, 이 경우의 점수는 후보 안 상대 위치(표준정규 누적분포)입니다.

## 추천 이유
추천 목록에는 종합 점수 대신 측면별 순위(후보 작품 중 기준과 닮은 순서)를 보여 줍니다. 종합 점수는 상위권이 모두 0.9대로 몰려 차이가 드러나지 않기 때문입니다(응답의 `works`에는 `score`, `axis_scores`와 함께 `axis_ranks`로 들어 있음).
상위 `top_n`편(기본 3)에는 기준 작품과 추천 작품의 설명 글(서사·내용·분위기·문체)과 측면별 순위를 LLM(`novel/explain`)에 넘겨 "무엇이 비슷한지" 한두 문장을 붙입니다(`works[].reason`). 원문 대신 설명 글만 넣으므로 호출 한 번에 입력 약 2,000토큰입니다. 설명 글이 없는 DB이거나 호출이 실패하면 이유 없이 목록만 보여 주고, Baseline 모드에서는 이유를 만들지 않습니다.

```
'Moby-Dick or, The Whale'와(과) 유사한 작품:
1. Captains Courageous — 문체 34위 · 내용 90위 · 서사 1위
   두 작품 모두 거대한 바다와 어선이라는 공간을 배경으로 선원들과 함께 항해하며 자연의 위협과 죽음의 공포를 마주하는 여정을 다룹니다.
...
(측면별 순위: 후보 159편 중 기준과 닮은 순서)
```

## 노드별 모델과 프롬프트 설정 (Langfuse)
프롬프트 본문과 노드별 설정은 Langfuse 프롬프트(`novel/router`, `novel/general`, `novel/grounded`, `novel/explain`)의 config로 관리합니다. Langfuse에 없거나 접속할 수 없으면 `prompts.py`의 기본값을 씁니다.

| config 항목 | router | general | grounded | explain | 설명 |
|---|---|---|---|---|---|
| `model` | `gemini-lite` | `gemini-lite` | `gpt-mini` | `gemini-lite` | 질문 종류(노드)마다 쓸 LiteLLM 모델 |
| `fallbacks` | `gemini-flash` | `gemini-flash` | `gemini-lite`, `gemini-flash` | `gemini-flash` | 키 오류·크레딧 소진·한도 초과 시 다음 모델 |
| `max_tokens` | 512 | 800 | 2000 | 800 | 출력 토큰 상한 |
| `reasoning_effort` | `minimal` | `minimal` | `low` | `minimal` | 추론(thinking) 수준. Gemini 3.5는 `minimal`이면 thinking 토큰을 쓰지 않음 |
| 기타 | `confidence_threshold` 0.5, `history_turns` 4, `history_chars` 400 | | `chunk_k` 4, `hybrid` true | `top_n` 3 | |

- 근거 질의 설정별 결과 (독해 질문 dev 16개, gemini-lite, 두 번 잰 평균. 한 번 잴 때마다 적합성이 0.5~0.7 오르내림):

  | 설정 | 인용 정확도 | 답변 적합성 | 근거 질의 입력 토큰 |
  |---|---|---|---|
  | 청크 8, 벡터만 | 83% | 3.50 | 4,420 |
  | 청크 4, 벡터만 (1회) | 81% | 3.00 | 2,470 |
  | 청크 4, 벡터+키워드 (기본값) | 82% | 3.56 | 2,480 |

  청크를 4개로 줄여도 키워드 검색을 함께 쓰면 8개일 때와 품질이 비슷하고 입력 토큰은 약 44% 줄어 이를 기본값으로 둡니다. 장면 문장형 `search_query`로 바꾸기 전(청크 8, 벡터만)은 인용 정확도 72.7%였습니다.
- 최종 평가셋 결과 (독해 질문 final 22개, 위 기본값, 모든 노드 gemini-lite, 두 번 잰 평균. 같은 청크 수의 Baseline B와 비교):

  | | 인용 정확도 | 답변 적합성 | 응답시간 중앙값 | 응답시간 p95 | 근거 질의 입력 토큰 |
  |---|---|---|---|---|---|
  | 제안 (청크 4, 벡터+키워드, 작품 분석 포함) | 85.8% | 3.45 | 3.8초 | 6~12초 | 2,340 |
  | Baseline B (청크 4, 원문 벡터 검색만) | 88.8% | 2.84 | 4.4초 | 16~22초 | 2,100 |

  인용 정확도는 한 번 잴 때마다 8%p 정도 달라져 두 방식의 차이는 오차 범위입니다. 답변 적합성은 Baseline B가 근거를 못 찾아 답을 보류하는 경우가 많아 차이가 납니다(인용 없는 답 12회 vs 5회, 44회 중). 질문 범주별 적합성은 인물 4.88, 사건 3.86, 전체서사 3.75, 문체 2.07로, "서술 방식이 어떤가" 같은 문체 질문은 장면 검색으로 근거를 찾기 어렵습니다.
- 분류·짧은 답변은 빠르고 한도가 넉넉한 Gemini lite, 인용 검증이 필요한 근거 질의는 OpenAI mini를 우선 씁니다. OpenAI 키가 없거나 크레딧이 없으면 그 모델은 10분 동안 건너뛰고 Gemini로 처리합니다. Gemini의 분당·일일 한도 초과는 건너뛰지 않고 다음 요청에서 다시 시도합니다.
- 모델이 지원하지 않는 인자(`reasoning_effort` 등)는 빼고 다시 호출합니다.
- 컨테이너가 뜰 때 `prompt-seed`가 없는 프롬프트만 등록합니다. 코드의 기본값을 바꾼 뒤 이미 등록된 프롬프트에 반영하려면 `docker compose exec backend python -m novel_graph.seed_prompts --update`를 실행합니다(바뀐 프롬프트만 새 버전으로 올리고 `production` 라벨을 붙임). Langfuse UI에서 고친 production 버전도 기본값으로 바뀌니 주의하세요.

## 비교용 설정과 평가
같은 그래프를 설정만 바꿔 비교할 수 있습니다 (`build_graph(repo, model, mode)`).
- `proposed`: 다차원 점수 + 근거 검증 RAG
- `baseline_a`: 청크 임베딩 평균 벡터로 내용 유사도만 검색
- `baseline_b`: 원문 청크만 검색하는 기본 RAG

평가 CLI(컨테이너 안에서 실행):
```bash
# 검색: 기준 작품별 유사 작품 순위를 nDCG@5로 비교 (평점 CSV의 공동 선호로 정답 생성)
docker compose exec backend python -m novel_graph.eval.run retrieval \
  --ratings books_ratings.csv --bases 42671,42324 --log runs.jsonl

# 독해 QA: 인용 정확도, 근거 커버리지, 답변 적합성, 응답시간(중앙값/p95)
docker compose exec backend python -m novel_graph.eval.run qa \
  --questions questions.json --log runs.jsonl
```
- 평점 CSV 열: `user_id, book_id, rating, title, pg_file_id, pg_id` (조인 키는 `pg_id`)
- `questions.json`: `[{"work": "Hamlet", "question": "..."}]` (선택: `"split": "dev"` 등을 쓰면 `--split`으로 거를 수 있음)
- `--log`를 주면 실행 조건(모델, 임베딩, 청크 크기, top-k, 프롬프트 해시·Langfuse 버전·config)과 결과 요약이 JSON Lines로 쌓입니다.
- `--model`을 주면 모든 노드가 그 모델을 씁니다(Baseline과 같은 LLM 조건). 주지 않으면 노드별 config의 모델을 씁니다.
- 인용 정확도와 답변 적합성은 LLM이 판정하므로 사람이 일부를 교차 확인하세요.

### 답변 적합성 채점 (`eval/judge.py`)
질문에 정답 요점(`key_points`, 원문과 대조해 검수한 2~4개 사실과 근거 청크·인용문)이 있으면 항목별로 채점합니다. 없으면 질문·답변만 보는 1~5점 채점을 씁니다.

| 항목 | 기준 | 점수 |
|---|---|---|
| 정확성 | 정답 요점·원문 인용과 모순되거나 틀린 진술이 있는가 | 1~5 |
| 완전성 | 정답 요점마다 충족 1 / 부분 0.5 / 누락 0의 평균 | 0~1 |
| 질문 대응 | 물은 것에 직접 답했는가, 관계없는 내용으로 채우지 않았는가 | 1~5 |
| **적합성** | (정확성 + (1 + 4×완전성) + 질문 대응) / 3 | 1~5 |

- 답변 보류("근거를 확인할 수 없습니다")는 LLM 없이 판정합니다. 원문에 답이 있는 질문(`answerable: true`)이면 최저점, 원문으로 답할 수 없는 질문이면 올바른 보류로 만점입니다.
- 채점은 `--judge-samples`번(기본 2) 반복해 평균하고, 반복 간 차이(`judge_spread_mean`)를 함께 기록합니다. 채점 모델(`--judge-model`)은 답변 모델과 다르게 둡니다.
- 결과에는 전체·질문 범주별 평균(`rubric`, `rubric_by_category`), 잘못된 보류 수, 질문별 요점 판정과 오류 진술이 들어갑니다.

```bash
docker compose exec backend python -m novel_graph.eval.run qa \
  --questions novel_graph/eval/sets/reading_questions.json --split dev \
  --model gemini-lite --judge-model gpt-mini --out qa_dev.json
```

### 사람 채점과의 일치도 (`eval/agreement.py`)
LLM 채점을 믿을 수 있는지 사람 채점과 비교합니다.
```bash
# 답변 20개를 뽑아 채점용 CSV 생성 (LLM 점수는 넣지 않음)
python -m novel_graph.eval.agreement export qa_dev.json human.csv --n 20
# CSV의 accuracy, responsiveness(1~5), point_1..4(covered/partial/missing)를 채운 뒤
python -m novel_graph.eval.agreement score qa_dev.json human.csv
```
순위 상관(Spearman), 평균 절대 차이, 요점 판정 일치율을 출력합니다.

## 환경 변수
| 이름 | 기본값 | 설명 |
|---|---|---|
| `LLM_MODEL` | `gemini-flash` | 노드 config에 `model`이 없을 때 쓰는 질의응답 모델명 |
| `LLM_FALLBACKS` | `gpt,claude-haiku` | 노드 config에 `fallbacks`가 없을 때 키 오류·크레딧 소진·한도 초과 시 순서대로 시도할 채팅 모델 (쉼표 구분) |
| `ANALYSIS_MODEL` | `LLM_MODEL` | 분석 그래프용 모델명 |
| `EMBED_MODEL` | `bge-m3` (`LITELLM_EMBEDDING_MODEL` 값이 있으면 그 값) | 임베딩 모델명 |
| `EMBED_FALLBACKS` | (없음) | 키 오류 시 시도할 임베딩 모델 (쉼표 구분) |
| `EMBED_DIM` | `1024` | 임베딩 차원 (DB 컬럼과 일치해야 함) |
| `EMBED_BATCH` | `64` | 임베딩 요청당 텍스트 수 |
| `EMBED_TPM` | Gemini `25000`, 그 외 `0` | 분당 임베딩 토큰 상한. Gemini 무료 키는 분당 약 3만 토큰이라 기본으로 이 값에 맞춰 나눠 보냄 (유료 키면 `0`) |
| `EMBED_RPM` | `0` | 분당 임베딩 텍스트 수 상한 (0이면 제한 없음. Gemini 무료 키는 분당 100건 제한이라 대량 분석 시 90 정도로 지정) |
| `SEGMENT_CHARS` | `14000` | 분석 구간 길이(글자) |
| `MAX_SEGMENTS` | `24` | 작품당 분석 구간 수 상한 |
| `ANALYSIS_CONCURRENCY` | `4` | 작품 내 구간 분석 동시 호출 수 |
| `SIM_CANDIDATES` | `500` | 유사도 계산 때 축마다 가져올 후보 작품 수 (작품 수보다 크게 두어 모든 축에 같은 후보가 들어가게 함) |
| `TEXT_CHUNK_WEIGHT` | `0.5` | 텍스트 질의에서 원문 청크 평균 벡터의 비중 (나머지는 내용/서사 서술 벡터) |
| `DATABASE_URL`, `LITELLM_BASE_URL`, `LITELLM_MASTER_KEY` | `.env` | 기존 설정 그대로 사용 |

## 구조
- `graph.py`, `nodes.py`, `state.py`: 질의 그래프 (route → search / clarify / fail / resolve → 작품별 work_info·work_sims·retrieve → general_answer / recommend_merge / grounded_answer, 설명 추천은 recommend_text. 추천 이유는 recommend_merge·recommend_text 안에서 explain 프롬프트로 생성)
- `prompts.py`, `seed_prompts.py`: Langfuse 프롬프트·노드별 설정 불러오기와 기본값 등록
- `analysis.py`: 분석 그래프 (load → embed_chunks → style → analyze_segments → synthesize → persist)
- `repository.py`: 저장소 인터페이스, `postgres_repo.py`(PostgreSQL+pgvector), `memory_repo.py`(테스트용 메모리 구현), `schema.sql`
- `scoring.py`, `style.py`, `citations.py`, `vecmath.py`: 점수 결합(축별 표준화), 문체 통계·기능어 빈도, 인용 검증, 벡터 계산
- `embeddings.py`, `llm.py`, `config.py`: 임베딩·LLM 호출과 설정
- `eval/`: 지표(`metrics.py`), 평점 기반 정답(`relevance.py`), 실행 조건 기록(`runlog.py`), 평가 CLI(`run.py`)

테스트: `pip install pytest` 후 `cd backend && python -m pytest tests` (외부 호출 없이 실행됩니다).

## 알려진 한계
- 문체를 묻는 독해 질문은 답변 적합성이 낮습니다(최종 평가셋 2.07). 원문 장면 대신 문체 통계·설명을 근거로 쓰는 개선이 필요합니다.
- 문체 통계의 문장 분리와 대화 비율은 영어 따옴표 규칙 기준입니다. 다른 언어에는 `style.py` 조정이 필요합니다.
- 평점은 점수식에 쓰지 않고, 평가 정답 생성과 검색 필터에만 사용합니다.
- LLM·임베딩 호출 한도(무료 티어 등)에 걸리면 재시도 후 해당 작품이 실패로 표시되며, 다시 실행하면 이어서 처리합니다.
