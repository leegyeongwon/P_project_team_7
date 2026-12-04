-- DB 컨테이너가 처음 만들어질 때(빈 볼륨) 자동 실행되는 초기화 스크립트
--
-- 팀 공용 스키마는 backend/novel_graph/schema.sql 하나입니다 (ng_* 테이블, 임베딩 1024차원).
-- docker-compose.yml 이 그 파일을 02_schema.sql 로 함께 넣어 주므로 여기서는 다시 정의하지 않습니다.
-- 백엔드도 시작할 때 같은 파일로 init_schema() 를 실행하므로(IF NOT EXISTS) 두 경로 모두 결과가 같습니다.
--
--   ng_works     작품 (work_id = 구텐베르크 번호)
--   ng_chunks    본문 청크 + 임베딩(vector(1024), HNSW 인덱스)
--   ng_analysis  작품 분석 결과(요약, 인물, 사건)
--   ng_features  작품 특징 벡터(문체 통계, 내용/서사 벡터)
--   ng_ratings   유저 평점 (1~5)
--   ng_work_stats (view) 작품별 평균 평점·평점 수
--
-- 데이터 적재: backend/dataset/README.md 참고
--
-- ===============================================
-- DB 접속 및 테이블 확인 방법
-- 0단계: 컨테이너 접속
--   docker exec -it novel_pgvector_db psql -U postgres -d novel_db
-- 1단계: 전체 테이블 목록 확인
--   \dt
-- 2단계: 테이블 구조 확인
--   \d ng_chunks
-- 3단계: 데이터 조회
--   SELECT work_id, title, author, avg_rating, rating_count FROM ng_work_stats ORDER BY rating_count DESC LIMIT 10;
--
-- 스키마를 바꾼 뒤 처음부터 다시 만들려면 (DB 데이터가 모두 지워짐):
--   docker compose down -v && docker compose up -d
-- ===============================================

CREATE EXTENSION IF NOT EXISTS vector;

-- litellm에서 사용하는 db
CREATE DATABASE litellm;

-- langfuse에서 사용하는 db
CREATE DATABASE langfuse;