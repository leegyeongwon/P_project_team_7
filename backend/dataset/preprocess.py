"""gutenberg_and_goodbooks-10k 원본을 작품/청크/평점 파일로 정리한다.

입력 폴더 구조 (구글 드라이브 zip을 푼 그대로):
    <raw>/books_ratings.csv   user_id, book_id, rating, title, pg_file_id, pg_id
    <raw>/texts/<제목>.txt     구텐베르크 원문 (파일 이름은 제목 기준)

출력 (<out>/):
    works.jsonl    작품 1개당 1줄: work_id(=pg_id), title, author, book_ids, ...
    chunks.jsonl   청크 1개당 1줄: chunk_id, work_id, seq, text, start, end
    ratings.csv    user_id, work_id, rating  ((유저, 작품) 중복 없음)
    texts/<work_id>.txt   머리말·꼬리말을 뺀 본문 (청크 start/end 는 이 파일 기준 위치)
    report.json    매칭 실패, 작가 미확인 등 점검용 요약

실행:
    python -m dataset.preprocess --raw data/raw --out data/processed
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

CHUNK_CHARS = 2000  # 청크 목표 길이(문자)
CHUNK_OVERLAP = 0  # 앞 청크와 겹치는 문자 수
AUTHORS_CSV = Path(__file__).with_name("authors.csv")  # 사람이 확인한 작가 표 (원문 추출보다 우선)

# ---------------------------------------------------------------- 제목 매칭


def decode_filename(name: str) -> str:
    """파일 이름의 '#U00e9' 같은 표기를 실제 문자로 바꾼다."""
    return re.sub(r"#U([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), name)


def title_key(title: str) -> str:
    """'Anne of Green Gables (Anne of Green Gables, #1)' 와 'Anne of Green Gables' 를 같은 키로 만든다."""
    t = re.sub(r"\s*\([^)]*#\d+[^)]*\)\s*$", "", title.strip())  # 시리즈 표기 제거
    return re.sub(r"[^\w]+", " ", t.lower()).strip()


# ---------------------------------------------------------------- 원문 정리

_START_RE = re.compile(r"^\*{3}\s*START OF[^*]*\*{3}.*$", re.I | re.M)  # 제목이 두 줄에 걸쳐도 매칭
_END_RE = re.compile(
    r"^[ \t]*\**[ \t]*(?:end of (?:the |this )?project gutenberg|\*{3}\s*end of)", re.I | re.M
)
_FOOTER_AUTHOR_RE = re.compile(r"project gutenberg e-?book of .+?,\s*by\s+(.+?)\s*$", re.I | re.M)
_BY_RE = re.compile(r"^\s*by\s+([A-Z][^\n]{1,60}?)\s*$", re.I | re.M)
_PRODUCER_RE = re.compile(
    r"^(?:produced|prepared|transcribed|e-?text prepared|this etext)\b", re.I
)


@dataclass
class CleanText:
    body: str
    author: Optional[str]
    author_source: Optional[str]  # footer / byline / None
    header_removed: bool
    footer_removed: bool


def _tidy_author(a: str) -> Optional[str]:
    a = re.sub(r"\s+", " ", a).strip(" .,_*")
    if not a or len(a) > 60:
        return None
    # 'CHARLES T BROOKS' 처럼 전부 대문자면 보기 좋게 바꾼다
    return a.title() if a.isupper() else a


_NOT_AUTHOR_RE = re.compile(r"introduc|translat|illustrat|edit|preface|notes?\b|foreword|drawings|pictures", re.I)


def _byline_author(head: str) -> Optional[str]:
    """머리 부분의 'By 작가' 줄에서 작가를 찾는다. 서문·번역·삽화 담당자의 'by' 는 건너뛴다."""
    for m in _BY_RE.finditer(head):
        before = head[: m.start()].rstrip().rsplit("\n", 1)[-1]
        line = head[m.start(): m.end()]
        if _NOT_AUTHOR_RE.search(before) or _NOT_AUTHOR_RE.search(line):
            continue
        a = _tidy_author(m.group(1))
        if a:
            return a
    return None


def _drop_leading_notices(text: str, max_paras: int = 10) -> tuple[str, bool]:
    """앞쪽 문단 max_paras 개 중 구텐베르크/제작자 안내가 있는 마지막 문단까지 지운다."""
    paras = list(re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\s*\Z)", text, re.S))[:max_paras]
    cut = None
    for m in paras:
        if re.search(r"gutenberg", m.group(0), re.I) or _PRODUCER_RE.match(m.group(0)):
            cut = m.end()
    return (text[cut:], True) if cut is not None else (text, False)


def clean_gutenberg(raw: str) -> CleanText:
    """구텐베르크 머리말(제작자 표기, START 표시)과 꼬리말(End of ... 이후)을 걷어낸다."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")

    author, src = None, None
    m = _FOOTER_AUTHOR_RE.search(text)
    if m:
        author, src = _tidy_author(m.group(1)), "footer"

    footer_removed = False
    m = _END_RE.search(text)
    if m and m.start() > len(text) * 0.5:  # 본문 중간의 우연한 일치는 무시
        text = text[: m.start()]
        footer_removed = True

    header_removed = False
    m = _START_RE.search(text)
    if m and m.start() < 20000:
        text = text[m.end():]
        header_removed = True
    else:
        # 'Produced by ...' 로 시작하는 첫 문단을 지운다
        head = text.lstrip()
        if _PRODUCER_RE.match(head):
            cut = head.find("\n\n")
            text = head[cut:] if cut != -1 else head
            header_removed = True

    # 'Note: Project Gutenberg also has an HTML version ...' 같은 안내 문단 제거
    text, dropped = _drop_leading_notices(text)
    header_removed = header_removed or dropped

    if author is None:
        author = _byline_author(text[:5000])
        src = "byline" if author else None

    body = text.strip("\n ")
    return CleanText(body, author, src, header_removed, footer_removed)


# ---------------------------------------------------------------- 청크 분할


@dataclass
class ChunkRec:
    chunk_id: str
    work_id: str
    seq: int
    text: str
    start: int
    end: int


def chunk_text(work_id: str, body: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[ChunkRec]:
    """문단 경계(빈 줄)를 지키며 size 글자 안팎으로 자른다.

    text == body[start:end] 가 항상 성립하므로 인용 위치를 원문에서 바로 찾을 수 있다.
    문단 하나가 size 를 넘으면 문장/공백 경계에서 다시 자른다.
    """
    spans: list[tuple[int, int]] = []  # 문단 (start, end)
    for m in re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\s*\Z)", body, re.S):
        s, e = m.start(), m.end()
        while e - s > size:  # 긴 문단 분할
            cut = _soft_cut(body, s, s + size)
            spans.append((s, cut))
            s = cut
            while s < e and body[s].isspace():
                s += 1
        if s < e:
            spans.append((s, e))

    chunks: list[ChunkRec] = []
    cur_s = cur_e = None
    for s, e in spans:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif e - cur_s <= size:
            cur_e = e
        else:
            chunks.append(_mk(work_id, len(chunks), body, cur_s, cur_e))
            ns = max(cur_s, cur_e - overlap) if overlap else s
            if overlap:
                ns = _soft_start(body, ns, s)
            cur_s, cur_e = ns, e
    if cur_s is not None:
        chunks.append(_mk(work_id, len(chunks), body, cur_s, cur_e))
    return chunks


def _soft_cut(body: str, lo: int, hi: int) -> int:
    """[lo, hi) 안에서 문장 끝 > 줄바꿈 > 공백 순으로 자를 위치를 찾는다."""
    window = body[lo:hi]
    floor = len(window) // 2
    for pat in (r"[.!?][\"'”’)]?\s", r"\n", r"\s"):
        last = None
        for m in re.finditer(pat, window):
            if m.end() >= floor:
                last = m.end()
        if last:
            return lo + last
    return hi


def _soft_start(body: str, pos: int, limit: int) -> int:
    """겹침 시작 위치를 다음 공백 뒤로 옮겨 단어가 잘리지 않게 한다."""
    while pos < limit and not body[pos].isspace():
        pos += 1
    while pos < limit and body[pos].isspace():
        pos += 1
    return pos


def _mk(work_id: str, seq: int, body: str, s: int, e: int) -> ChunkRec:
    return ChunkRec(f"{work_id}-{seq}", work_id, seq, body[s:e], s, e)


# ---------------------------------------------------------------- 전체 흐름


@dataclass
class WorkRec:
    work_id: str
    title: str
    author: Optional[str]
    source_url: str
    book_ids: list[int] = field(default_factory=list)
    titles: list[str] = field(default_factory=list)
    pg_file_id: str = ""
    text_file: str = ""
    n_chars: int = 0
    n_chunks: int = 0
    n_ratings: int = 0
    author_source: Optional[str] = None


def read_ratings(path: Path) -> list[dict]:
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read_authors(path: Path = AUTHORS_CSV) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf8", newline="") as f:
        return {r["work_id"].strip(): r["author"].strip() for r in csv.DictReader(f) if r["author"].strip()}


def build(raw: Path, out: Path, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> dict:
    rows = read_ratings(raw / "books_ratings.csv")
    known_authors = read_authors()

    # pg_id 가 같으면 같은 작품 (예: 'Faust' 와 'Faust: First Part')
    works: dict[str, WorkRec] = {}
    count_by_title: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        wid = str(int(r["pg_id"]))
        w = works.get(wid)
        if w is None:
            w = works[wid] = WorkRec(
                work_id=wid,
                title=r["title"].strip(),
                author=None,
                source_url=f"https://www.gutenberg.org/ebooks/{wid}",
                pg_file_id=r["pg_file_id"],
            )
        bid = int(r["book_id"])
        if bid not in w.book_ids:
            w.book_ids.append(bid)
        t = r["title"].strip()
        if t not in w.titles:
            w.titles.append(t)
        count_by_title[(wid, t)] += 1
    for w in works.values():  # 평점이 가장 많은 제목을 대표 제목으로
        w.title = max(w.titles, key=lambda t: count_by_title[(w.work_id, t)])

    # 원문 파일과 작품 연결
    files = {title_key(decode_filename(p.stem)): p for p in sorted((raw / "texts").glob("*.txt"))}
    unmatched_works, used = [], set()
    for w in works.values():
        p = next((files[title_key(t)] for t in w.titles if title_key(t) in files), None)
        if p is None:
            unmatched_works.append(w.title)
            continue
        w.text_file = p.name
        used.add(p.name)
    unmatched_files = sorted(p.name for p in files.values() if p.name not in used)

    # 평점: (유저, 작품) 중복은 평균을 반올림 (4.5 -> 5)
    agg: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in rows:
        agg[(r["user_id"].strip(), str(int(r["pg_id"])))].append(int(r["rating"]))
    ratings = [(u, wid, int(sum(v) / len(v) + 0.5)) for (u, wid), v in agg.items()]
    per_work: dict[str, int] = defaultdict(int)
    for _, wid, _ in ratings:
        per_work[wid] += 1

    out.mkdir(parents=True, exist_ok=True)
    (out / "texts").mkdir(exist_ok=True)
    no_author, no_footer = [], []
    n_chunks_total = 0
    with (out / "chunks.jsonl").open("w", encoding="utf8") as cf:
        for w in sorted(works.values(), key=lambda x: int(x.work_id)):
            w.n_ratings = per_work[w.work_id]
            if not w.text_file:
                continue
            ct = clean_gutenberg((raw / "texts" / w.text_file).read_text(encoding="utf8"))
            if w.work_id in known_authors:  # 새 작품이 추가되면 authors.csv 에도 한 줄 추가
                w.author, w.author_source = known_authors[w.work_id], "authors.csv"
            else:
                w.author, w.author_source = ct.author, ct.author_source
            if not w.author:
                no_author.append(w.title)
            if not ct.footer_removed:
                no_footer.append(w.title)
            (out / "texts" / f"{w.work_id}.txt").write_text(ct.body, encoding="utf8")
            chunks = chunk_text(w.work_id, ct.body, size, overlap)
            w.n_chars, w.n_chunks = len(ct.body), len(chunks)
            n_chunks_total += len(chunks)
            for c in chunks:
                cf.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    with (out / "works.jsonl").open("w", encoding="utf8") as wf:
        for w in sorted(works.values(), key=lambda x: int(x.work_id)):
            wf.write(json.dumps(asdict(w), ensure_ascii=False) + "\n")

    with (out / "ratings.csv").open("w", encoding="utf8", newline="") as rf:
        wr = csv.writer(rf)
        wr.writerow(["user_id", "work_id", "rating"])
        wr.writerows(ratings)

    report = {
        "works": len(works),
        "works_with_text": sum(1 for w in works.values() if w.text_file),
        "chunks": n_chunks_total,
        "chunk_chars": size,
        "chunk_overlap": overlap,
        "total_chars": sum(w.n_chars for w in works.values()),
        "rating_rows_raw": len(rows),
        "ratings": len(ratings),
        "users": len({u for u, _, _ in ratings}),
        "unmatched_works": unmatched_works,
        "unmatched_files": unmatched_files,
        "no_author": no_author,
        "footer_not_found": no_footer,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw", help="zip을 푼 폴더 (books_ratings.csv, texts/)")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--chunk-chars", type=int, default=CHUNK_CHARS)
    ap.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    a = ap.parse_args()
    rep = build(Path(a.raw), Path(a.out), a.chunk_chars, a.overlap)
    summary = {k: v for k, v in rep.items() if not isinstance(v, list)}
    summary.update({k: len(v) for k, v in rep.items() if isinstance(v, list)})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
