"""dataset 전처리 테스트 (DB·외부 호출 없음)."""
import csv
import json

from dataset.preprocess import build, chunk_text, clean_gutenberg, decode_filename, title_key

RAW = """Produced by Someone and the PG Team




PRIDE AND PREJUDICE

By Jane Austen


Chapter 1

It is a truth universally acknowledged, that a single man in possession
of a good fortune, must be in want of a wife.

However little known the feelings or views of such a man may be.




End of the Project Gutenberg EBook of Pride and Prejudice, by Jane Austen

*** license text ***
"""


def test_clean_gutenberg_strips_header_footer_and_finds_author():
    ct = clean_gutenberg(RAW)
    assert ct.body.startswith("PRIDE AND PREJUDICE")
    assert "Project Gutenberg" not in ct.body and "Produced by" not in ct.body
    assert ct.author == "Jane Austen" and ct.author_source == "footer"


def test_byline_skips_introduction_credit():
    ct = clean_gutenberg("DOCTOR DOLITTLE\n\nIntroduction\nby Hugh Walpole\n\nBy Hugh Lofting\n\nText " * 1)
    assert ct.author == "Hugh Lofting"


def test_title_key_matches_series_and_filenames():
    assert title_key("Anne of Green Gables (Anne of Green Gables, #1)") == title_key("Anne of Green Gables")
    assert title_key("Faust: First Part") == title_key("Faust First Part")
    assert title_key("Whose Body?  (Lord Peter Wimsey, #1)") == title_key("Whose Body")
    assert title_key("My Ántonia") == title_key(decode_filename("My #U00c1ntonia"))


def test_chunk_offsets_match_body_and_respect_size():
    body = "\n\n".join(("Sentence number %d is here. " % i) * (i % 7 + 1) for i in range(300))
    body += "\n\n" + "x" * 5000  # 문단 하나가 청크보다 긴 경우
    chunks = chunk_text("1", body, size=500)
    assert [c.seq for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert body[c.start:c.end] == c.text
        assert 0 < len(c.text) <= 500
    assert chunks[-1].end == len(body)


def test_build_merges_same_pg_id_and_dedups_ratings(tmp_path):
    raw = tmp_path / "raw"
    (raw / "texts").mkdir(parents=True)
    (raw / "texts" / "Faust First Part.txt").write_text(RAW.replace("Jane Austen", "Goethe"), encoding="utf8")
    with (raw / "books_ratings.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "book_id", "rating", "title", "pg_file_id", "pg_id"])
        w.writerow([1, 2297, 5, "Faust: First Part", "14460-8", 14460])
        w.writerow([1, 5853, 4, "Faust", "14460-8", 14460])  # 같은 유저, 같은 작품
        w.writerow([2, 2297, 3, "Faust: First Part", "14460-8", 14460])
    rep = build(raw, tmp_path / "out", size=200)
    assert rep["works"] == 1 and rep["unmatched_works"] == [] and rep["ratings"] == 2
    work = json.loads((tmp_path / "out" / "works.jsonl").read_text(encoding="utf8"))
    assert work["work_id"] == "14460" and work["title"] == "Faust: First Part"
    assert sorted(work["book_ids"]) == [2297, 5853]
    assert work["author"] == "Johann Wolfgang von Goethe"  # authors.csv 우선
    rows = list(csv.DictReader((tmp_path / "out" / "ratings.csv").open(encoding="utf8")))
    assert {(r["user_id"], r["rating"]) for r in rows} == {("1", "5"), ("2", "3")}  # 4.5 -> 5 (반올림)
