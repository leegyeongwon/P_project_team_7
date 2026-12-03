-- 예시 테이블 생성 코드이고, 추후 변경

-- ===============================================
-- DB 접속 및 테이블 확인 방법
-- 0단계: 컨테이너 접속
-- docker exec -it novel_pgvector_db psql -U postgres -d <table name>

-- 1단계: 전체 테이블 목록 확인
-- \dt

-- 2단계: 특정 테이블의 컬럼 및 타입 구조 확인 (예: 테이블명이 novels인 경우)
-- \d <table name>

-- 3단계: 실제 데이터 10줄 조회 (세미콜론 필수)
-- SELECT * FROM <talbe name> LIMIT 10;
-- ===============================================

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS test (
    id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector(1024)   -- bge-m3는 1024차원
);

-- litellm에서 사용하는 db
CREATE DATABASE litellm;

-- langfuse에서 사용하는 db
CREATE DATABASE langfuse;