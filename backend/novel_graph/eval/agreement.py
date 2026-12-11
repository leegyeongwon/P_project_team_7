"""사람 채점과 LLM 채점(judge.py)의 일치도.

1) export: qa 결과(run.py qa --out)에서 답변 N개를 뽑아 사람이 채점할 CSV를 만든다 (LLM 점수는 넣지 않음)
2) 사람이 CSV의 accuracy, responsiveness(1~5)와 point_1..point_4(covered/partial/missing)를 채운다
3) score: 사람 점수와 LLM 점수의 순위 상관(Spearman), 평균 절대 차이, 요점 판정 일치율을 계산한다

  python -m novel_graph.eval.agreement export result.json human.csv --n 20 --mode proposed
  python -m novel_graph.eval.agreement score result.json human.csv --mode proposed
"""
import argparse
import csv
import json
import random
import statistics
from typing import Optional

from .judge import _POINT_SCORE, overall

FIELDS = ["id", "question", "answer", "key_points", "accuracy", "responsiveness", "point_1", "point_2", "point_3", "point_4", "memo"]


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1  # 동점은 평균 순위
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> Optional[float]:
    if len(a) < 3:
        return None
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else None


def _judged(result: dict, mode: str) -> list[dict]:
    return [d for d in result[mode]["details"] if d.get("judge") and not d["judge"]["abstained"]]


def export(result: dict, path: str, n: int, mode: str, key_points: dict[str, list[dict]], seed: int = 7) -> int:
    rows = _judged(result, mode)
    random.Random(seed).shuffle(rows)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for d in rows[:n]:
            kps = key_points.get(d["id"], [])
            w.writerow({"id": d["id"], "question": d["question"], "answer": d["answer"],
                        "key_points": "\n".join(f"{i}. {p['point']}" for i, p in enumerate(kps, 1))})
    return min(n, len(rows))


def score(result: dict, path: str, mode: str) -> dict:
    llm_by_id = {d["id"]: d["judge"] for d in _judged(result, mode)}
    human, model, point_pairs = [], [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            j = llm_by_id.get(row["id"])
            if j is None or not row.get("accuracy") or not row.get("responsiveness"):
                continue
            statuses = [row.get(f"point_{i}", "").strip() for i in range(1, 5)]
            statuses = [s for s in statuses if s in _POINT_SCORE]
            comp = sum(_POINT_SCORE[s] for s in statuses) / len(statuses) if statuses else 0.0
            human.append(overall(float(row["accuracy"]), comp, float(row["responsiveness"])))
            model.append(j["relevance"])
            # 요점 판정 일치: LLM 첫 번째 채점과 비교
            for h, m in zip(statuses, (j.get("point_status") or [[]])[0]):
                point_pairs.append(h == m)
    return {
        "n": len(human),
        "spearman": spearman(human, model),
        "mean_abs_diff": statistics.mean(abs(a - b) for a, b in zip(human, model)) if human else None,
        "human_mean": statistics.mean(human) if human else None,
        "llm_mean": statistics.mean(model) if model else None,
        "point_agreement": sum(point_pairs) / len(point_pairs) if point_pairs else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["export", "score"])
    p.add_argument("result", help="run.py qa --out 결과 JSON")
    p.add_argument("csv")
    p.add_argument("--mode", default="proposed", choices=["proposed", "baseline_b"])
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--questions", default="novel_graph/eval/sets/reading_questions.json")
    a = p.parse_args()
    with open(a.result, encoding="utf-8") as f:
        result = json.load(f)
    if a.cmd == "export":
        with open(a.questions, encoding="utf-8") as f:
            qs = json.load(f)
        qs = qs["questions"] if isinstance(qs, dict) else qs
        kp = {q["id"]: q.get("key_points", []) for q in qs}
        print(export(result, a.csv, a.n, a.mode, kp), "rows ->", a.csv)
    else:
        print(json.dumps(score(result, a.csv, a.mode), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
