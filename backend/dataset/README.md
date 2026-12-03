# dataset: 새 데이터셋 전처리 + DB 적재

대상 데이터: `gutenberg_and_goodbooks-10k.zip` (팀 구글 드라이브, 2026-12-02 기준)
- `books_ratings.csv`: goodbooks-10k 평점 215,970건 (유저 38,701명, 1~5점)
- `texts/*.txt`: 구텐베르크 원문 161개 파일 = 작품 160개 (`Faust`와 `Faust: First Part`는 같은 pg_id라 한 작품으로 합침)

DB 스키마는 `novel_graph/schema.sql`(ng_* 테이블, 1024차원, bge-m3)을 그대로 씁니다. `work_id`는 구텐베르크 번호(`pg_id`)입니다.

## 1. 데이터 놓기
zip을 `backend/data/raw/`에 풉니다 (이 폴더는 git에 올라가지 않습니다).
```
backend/data/raw/books_ratings.csv
backend/data/raw/texts/Pride and Prejudice.txt ...
```

## 2. 전처리 (DB 없이 실행 가능, 10초 내외)
```bash
cd backend
python -m dataset.preprocess --raw data/raw --out data/processed
```
- 구텐베르크 머리말·꼬리말(라이선스) 제거, 본문은 `data/processed/texts/<work_id>.txt`
- 문단 경계를 지키며 약 2,000자 청크로 분할 (`--chunk-chars`, `--overlap`으로 조절). `text == 본문[start:end]`가 항상 성립해서 인용 위치를 그대로 쓸 수 있음
- 작가는 `dataset/authors.csv`(사람이 확인한 표)를 우선 쓰고, 없으면 원문에서 추출
- 같은 유저가 같은 작품을 두 번 평가한 경우(Faust 2판본) 평균을 반올림
- 점검 결과는 `data/processed/report.json` (매칭 실패 작품, 작가 미확인 등)

결과(기본값): 작품 160 · 청크 49,767 · 본문 약 8,400만 자 · 평점 215,961

## 3. DB 적재 (docker compose 실행 중일 때)
```bash
docker compose exec backend python -m dataset.load --data data/processed
```
- 작품·청크·평점을 한 트랜잭션으로 넣습니다. 몇 번을 다시 실행해도 결과가 같습니다.
- 청크 본문이 바뀐 경우에만 그 청크의 임베딩을 지우고, 줄어든 청크는 삭제합니다.
- 일부만: `--only 42671,84` / 평점 제외: `--skip-ratings`

## 4. 분석(임베딩 + LLM 분석)
```bash
docker compose exec backend python -m dataset.load --data data/processed --analyze 42671,84
```
윤성님 `novel_graph` 분석 그래프를 그대로 호출합니다. **전체 160작품은 텍스트가 약 2,000만 토큰이라 Gemini 무료 키(분당 약 3만 토큰)로는 임베딩만 10시간 이상** 걸립니다. 데모할 작품부터 골라서 돌리세요.

## 테스트
```bash
cd backend && python -m pytest tests/test_dataset.py
```
