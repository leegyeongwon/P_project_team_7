-- novel_graph가 사용하는 스키마 (임베딩 차원 1024)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS ng_works (
    work_id   TEXT PRIMARY KEY,
    title     TEXT NOT NULL,
    author    TEXT,
    source_url TEXT,
    extra     JSONB NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS ng_chunks (
    chunk_id  TEXT PRIMARY KEY,
    work_id   TEXT NOT NULL REFERENCES ng_works(work_id) ON DELETE CASCADE,
    seq       INT  NOT NULL,
    text      TEXT NOT NULL,
    start_pos INT  NOT NULL,
    end_pos   INT  NOT NULL,
    embedding vector(1024),
    UNIQUE (work_id, seq)
);
CREATE INDEX IF NOT EXISTS ng_chunks_work_idx ON ng_chunks (work_id, seq);
CREATE INDEX IF NOT EXISTS ng_chunks_emb_idx ON ng_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS ng_analysis (
    work_id               TEXT PRIMARY KEY REFERENCES ng_works(work_id) ON DELETE CASCADE,
    summary               TEXT NOT NULL,
    content_description   TEXT NOT NULL,
    narrative_description TEXT NOT NULL,
    characters            JSONB NOT NULL DEFAULT '[]',
    events                JSONB NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS ng_features (
    work_id        TEXT PRIMARY KEY REFERENCES ng_works(work_id) ON DELETE CASCADE,
    style_stats    DOUBLE PRECISION[] NOT NULL,
    content_vec    vector(1024) NOT NULL,
    narrative_vec  vector(1024) NOT NULL,
    chunk_mean_vec vector(1024)
);

CREATE TABLE IF NOT EXISTS ng_ratings (
    user_id  TEXT NOT NULL,
    work_id  TEXT NOT NULL,
    rating   SMALLINT NOT NULL CHECK (rating BETWEEN 1 AND 5),
    PRIMARY KEY (user_id, work_id)
);
CREATE INDEX IF NOT EXISTS ng_ratings_work_idx ON ng_ratings (work_id);

CREATE OR REPLACE VIEW ng_work_stats AS
SELECT w.work_id, w.title, w.author,
       AVG(r.rating)::float AS avg_rating,
       COUNT(r.rating)::int AS rating_count
FROM ng_works w LEFT JOIN ng_ratings r ON r.work_id = w.work_id
GROUP BY w.work_id, w.title, w.author;
