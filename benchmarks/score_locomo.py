"""Re-score saved LoCoMo answers with the metrics papers report.

Engram's answers are already in rows.jsonl, so scoring never needs a re-run:

* F1  -- the original LoCoMo metric (Maharana et al., ACL 2024), computed
         exactly like snap-research/locomo task_eval/evaluation.py: normalise,
         Porter-stem, token-overlap F1; multi-hop (cat 1) averages per-part F1
         over comma-split sub-answers; open-domain (cat 3) keeps the gold text
         before ';'; adversarial (cat 5) scores 1 only if the answer contains
         "no information available" or "not mentioned".
* B1  -- BLEU-1 (unigram BLEU, smoothing method1), as reported by Mem0.
* J   -- LLM-as-a-Judge with the Mem0 paper's prompt (lenient, binary), on
         categories 1-4 only (1,540 questions), as in the Mem0 paper. Needs
         --judge (one model call per question); results are cached in
         scored.jsonl so an interrupted run resumes. --official-judge grades
         it again with the Mem0 paper's own judge model on OpenAI,
         --series-judge with our fixed OpenAI judge (same prompt).

The official LoCoMo number is F1 over all 1,986 questions, adversarial
included; it is printed first. It is meaningful for runs asked in LoCoMo's
own QA format (run_locomo.py --official-format: short answers, the date hint
and the adversarial answer options).

Our own strict judge (the `correct` field written by run_locomo.py) is kept
alongside: it stays the internal before/after metric, because the lenient J
prompt accepts "right topic, wrong specifics" answers.

    python benchmarks/score_locomo.py benchmarks/results/locomo-<run>
    python benchmarks/score_locomo.py benchmarks/results/locomo-<run> --judge --workers 6

Grades from two judge models must never be compared or mixed. When the judge
model differs from the one that graded a run, add --rejudge-strict (re-grades
every strict verdict) and write to a new --out directory.

Needs nltk (Porter stemmer and BLEU): pip install nltk
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envfile import load_env_file  # noqa: E402
from judge import (  # noqa: E402
    DEFAULT_MODEL,
    MEM0_OFFICIAL_JUDGE,
    SERIES_JUDGE,
    OpenCodeJudge,
    official_judge,
)
from merge_results import expand_runs, load_rows  # noqa: E402

_stemmer = PorterStemmer()
_smooth = SmoothingFunction().method1
STANDARD_CATEGORIES = ("single_hop", "multi_hop", "temporal", "open_domain")


# --- LoCoMo F1 (port of snap-research/locomo task_eval/evaluation.py) ---------


def _normalize_answer(s: str) -> str:
    s = s.replace(",", "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())


def _f1_score(prediction: str, ground_truth: str) -> float:
    pred = [_stemmer.stem(w) for w in _normalize_answer(prediction).split()]
    gold = [_stemmer.stem(w) for w in _normalize_answer(ground_truth).split()]
    same = sum((Counter(pred) & Counter(gold)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def _f1_multi(prediction: str, ground_truth: str) -> float:
    preds = [p.strip() for p in prediction.split(",")]
    golds = [g.strip() for g in ground_truth.split(",")]
    return sum(max(_f1_score(p, g) for p in preds) for g in golds) / len(golds)


def locomo_f1(prediction: str, gold: str, category: int) -> float:
    gold = str(gold)
    if category == 3:
        gold = gold.split(";")[0].strip()
    if category in (2, 3, 4):
        return _f1_score(prediction, gold)
    if category == 1:
        return _f1_multi(prediction, gold)
    if category == 5:
        low = prediction.lower()
        return 1.0 if ("no information available" in low or "not mentioned" in low) else 0.0
    raise ValueError(f"unknown LoCoMo category {category}")


def bleu1(prediction: str, gold: str) -> float:
    pred = re.findall(r"\w+", prediction.lower())
    ref = re.findall(r"\w+", str(gold).lower())
    if not pred or not ref:
        return 0.0
    return sentence_bleu([ref], pred, weights=(1, 0, 0, 0), smoothing_function=_smooth)


# --- scoring ---------------------------------------------------------------------


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict]) -> dict:
    std = [r for r in rows if r["category_name"] in STANDARD_CATEGORIES]
    adv = [r for r in rows if r["category_name"] == "adversarial"]
    judged_j = [r for r in std if r.get("j_mem0") is not None]

    def block(group: list[dict]) -> dict:
        jj = [r for r in group if r.get("j_mem0") is not None]
        jo = [r for r in group if r.get("j_official") is not None]
        js = [r for r in group if r.get("j_series") is not None]
        return {
            "n": len(group),
            "J_mem0": round(100 * _mean([float(r["j_mem0"]) for r in jj]), 2) if jj else None,
            "J_official": (
                round(100 * _mean([float(r["j_official"]) for r in jo]), 2) if jo else None
            ),
            "J_series": round(100 * _mean([float(r["j_series"]) for r in js]), 2) if js else None,
            "F1": round(100 * _mean([r["f1"] for r in group]), 2),
            "BLEU1": round(100 * _mean([r["bleu1"] for r in group]), 2),
            "strict_judge": round(100 * _mean([float(bool(r["correct"])) for r in group]), 2),
        }

    by_cat = defaultdict(list)
    for r in std:
        by_cat[r["category_name"]].append(r)
    all_by_cat = defaultdict(list)
    for r in rows:
        all_by_cat[r["category_name"]].append(r)
    return {
        # The LoCoMo paper's own number: F1 over every question, adversarial included.
        "official_f1": {
            "overall": round(100 * _mean([r["f1"] for r in rows]), 2),
            "n": len(rows),
            "by_category": {
                k: round(100 * _mean([r["f1"] for r in v]), 2)
                for k, v in sorted(all_by_cat.items())
            },
        },
        "standard_1540": block(std),
        "standard_by_category": {k: block(v) for k, v in sorted(by_cat.items())},
        "adversarial": {
            "n": len(adv),
            "locomo_rule": round(100 * _mean([r["f1"] for r in adv]), 2),
            "strict_judge": round(100 * _mean([float(bool(r["correct"])) for r in adv]), 2),
        },
        "all_1986_strict_judge": round(100 * _mean([float(bool(r["correct"])) for r in rows]), 2),
        "j_mem0_judged": len(judged_j),
        "j_mem0_failures": sum(1 for r in std if r.get("j_mem0_failed")),
        "j_official_failures": sum(1 for r in std if r.get("j_official_failed")),
        "j_series_failures": sum(1 for r in std if r.get("j_series_failed")),
    }


def print_summary(s: dict, judge_model: str | None) -> None:
    off = s["official_f1"]
    print("\n" + "=" * 70)
    print(f"OFFICIAL LoCoMo F1 (Maharana et al. 2024): all 5 categories, n={off['n']}")
    print("=" * 70)
    print(f"  overall F1: {off['overall']:.2f}")
    print("  " + "  ".join(f"{k} {v:.2f}" for k, v in off["by_category"].items()))
    std = s["standard_1540"]
    print("\n" + "=" * 70)
    print(f"STANDARD LoCoMo view: categories 1-4, n={std['n']} (adversarial excluded)")
    print("=" * 70)
    j = "-" if std["J_mem0"] is None else f"{std['J_mem0']:.2f}"
    print(f"  J (Mem0 judge prompt{', ' + judge_model if judge_model else ''}): {j}")
    if std["J_official"] is not None:
        print(f"  J (Mem0 judge prompt, official judge {MEM0_OFFICIAL_JUDGE}): "
              f"{std['J_official']:.2f}")
    if std["J_series"] is not None:
        print(f"  J (Mem0 judge prompt, fixed judge {SERIES_JUDGE}): {std['J_series']:.2f}")
    print(f"  F1 (LoCoMo official):  {std['F1']:.2f}")
    print(f"  BLEU-1:                {std['BLEU1']:.2f}")
    print(f"  our strict judge:      {std['strict_judge']:.2f}")
    print(f"\n  {'category':<12} {'n':>5} {'J':>7} {'F1':>7} {'B1':>7} {'strict':>7}")
    for cat, b in s["standard_by_category"].items():
        jv = "-" if b["J_mem0"] is None else f"{b['J_mem0']:.2f}"
        print(f"  {cat:<12} {b['n']:>5} {jv:>7} {b['F1']:>7.2f} {b['BLEU1']:>7.2f} "
              f"{b['strict_judge']:>7.2f}")
    a = s["adversarial"]
    print(f"\n  adversarial (n={a['n']}, reported separately): LoCoMo string rule "
          f"{a['locomo_rule']:.2f} | our strict judge {a['strict_judge']:.2f}")
    print(f"  all 1,986 questions, our strict judge: {s['all_1986_strict_judge']:.2f}")
    if s["j_mem0_failures"]:
        print(f"  ! {s['j_mem0_failures']} J judge failure(s) — re-run with --judge to retry them")
    if s["j_official_failures"]:
        print(f"  ! {s['j_official_failures']} official J failure(s) — re-run with "
              "--official-judge to retry them")
    if s["j_series_failures"]:
        print(f"  ! {s['j_series_failures']} fixed-judge J failure(s) — re-run with "
              "--series-judge to retry them")


def run_judge_models(runs: list[str]) -> set[str]:
    """Judge models that wrote the strict verdicts of these runs (from summary.json)."""
    models: set[str] = set()
    for run in runs:
        path = Path(run)
        summary = (path if path.is_dir() else path.parent) / "summary.json"
        if summary.is_file():
            config = json.loads(summary.read_text(encoding="utf-8")).get("config") or {}
            if config.get("judge_model"):
                models.add(config["judge_model"])
    return models


def main() -> int:
    p = argparse.ArgumentParser(description="Re-score saved LoCoMo answers (F1, BLEU-1, J).")
    p.add_argument("runs", nargs="+", help="run directories (or rows.jsonl files) to score")
    p.add_argument("--judge", action="store_true",
                   help="also compute J with the Mem0 prompt (one model call per question)")
    p.add_argument("--judge-model", default=DEFAULT_MODEL)
    p.add_argument("--rejudge-strict", action="store_true",
                   help="with --judge: re-grade every strict verdict, not only failures "
                        "(needed when the run was graded by another judge model)")
    p.add_argument("--official-judge", action="store_true",
                   help=f"also grade J with the Mem0 paper's own judge ({MEM0_OFFICIAL_JUDGE} "
                        "on OpenAI; needs OPENAI_API_KEY)")
    p.add_argument("--series-judge", action="store_true",
                   help=f"also grade J with our fixed judge ({SERIES_JUDGE} on OpenAI)")
    p.add_argument("--workers", type=int, default=6, help="parallel judge calls")
    p.add_argument("--out", default=None,
                   help="output directory (default: the first run directory)")
    args = p.parse_args()
    args.runs = expand_runs(args.runs)
    load_env_file()

    if args.judge and not args.rejudge_strict:
        older = run_judge_models(args.runs) - {args.judge_model}
        if older:
            print(f"strict verdicts in these runs were graded by {', '.join(sorted(older))}, "
                  f"not {args.judge_model}; add --rejudge-strict (and a new --out) so every "
                  "grade comes from one judge", file=sys.stderr)
            return 2

    rows = load_rows(args.runs)
    if not rows:
        print("no rows found", file=sys.stderr)
        return 1
    out_dir = Path(args.out or (args.runs[0] if Path(args.runs[0]).is_dir()
                                else Path(args.runs[0]).parent))
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_path = out_dir / "scored.jsonl"

    # Reuse earlier verdicts (resume) when the same answer was already judged by
    # the same judge model; verdicts of another judge model are ignored.
    cache: dict[tuple, dict] = {}
    official_cache: dict[tuple, dict] = {}  # always one model, so any earlier verdict counts
    series_cache: dict[tuple, dict] = {}  # verdicts of SERIES_JUDGE only
    if scored_path.exists():
        for line in scored_path.read_text(encoding="utf-8").splitlines():
            old = json.loads(line)
            key = (old["sample_id"], old["q_idx"], old["predicted"])
            if old.get("judge_model") == args.judge_model:
                cache[key] = old
            if "j_official" in old:
                official_cache[key] = old
            if old.get("j_series_model") == SERIES_JUDGE:
                series_cache[key] = old

    for r in rows:
        r["f1"] = locomo_f1(r["predicted"], r["gold"], int(r["category"]))
        r["bleu1"] = bleu1(r["predicted"], r["gold"])
        key = (r["sample_id"], r["q_idx"], r["predicted"])
        old = cache.get(key, {})
        for name in ("j_mem0", "j_mem0_reason", "j_mem0_failed", "strict_rejudged",
                     "judge_model"):
            if name in old:
                r[name] = old[name]
        if old.get("strict_rejudged"):
            r["correct"], r["judged"] = old["correct"], old["judged"]
        for name in ("j_official", "j_official_reason", "j_official_failed"):
            if name in official_cache.get(key, {}):
                r[name] = official_cache[key][name]
        for name in ("j_series", "j_series_reason", "j_series_failed", "j_series_model"):
            if name in series_cache.get(key, {}):
                r[name] = series_cache[key][name]

    openai_judges = []
    if args.official_judge:
        openai_judges.append(("j_official", "official judge", MEM0_OFFICIAL_JUDGE))
    if args.series_judge:
        openai_judges.append(("j_series", "fixed judge", SERIES_JUDGE))
    for field, label, model in openai_judges:
        with official_judge(model) as judge:
            todo = [r for r in rows if r["category_name"] in STANDARD_CATEGORIES
                    and (r.get(field) is None or r.get(f"{field}_failed"))]
            print(f"J (Mem0 prompt, {label} {model}): {len(todo)} to judge")

            def run_openai(r: dict) -> None:
                res = judge.judge_mem0(question=r["question"], gold_answer=str(r["gold"]),
                                       predicted_answer=r["predicted"])
                r[field] = res.correct if res.judged else None
                r[f"{field}_reason"] = res.reason
                r[f"{field}_failed"] = not res.judged
                if field == "j_series":
                    r["j_series_model"] = model

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                jobs = [pool.submit(run_openai, r) for r in todo]
                for i, f in enumerate(as_completed(jobs), 1):
                    f.result()
                    if i % 100 == 0 or i == len(todo):
                        print(f"  ... {i}/{len(todo)} judged")

    if args.judge:
        with OpenCodeJudge(model=args.judge_model) as judge:
            todo = [r for r in rows if r["category_name"] in STANDARD_CATEGORIES
                    and (r.get("j_mem0") is None or r.get("j_mem0_failed"))]
            retry = [r for r in rows if r.get("judged") is False
                     or (args.rejudge_strict and not r.get("strict_rejudged"))]
            print(f"J (Mem0 prompt, {args.judge_model}): {len(todo)} to judge; strict re-judge "
                  f"of {len(retry)} answer(s)")

            def run_j(r: dict) -> None:
                res = judge.judge_mem0(question=r["question"], gold_answer=str(r["gold"]),
                                       predicted_answer=r["predicted"])
                r["j_mem0"] = res.correct if res.judged else None
                r["j_mem0_reason"] = res.reason
                r["j_mem0_failed"] = not res.judged
                r["judge_model"] = args.judge_model

            def run_strict(r: dict) -> None:
                res = judge.judge(question=r["question"], gold_answer=str(r["gold"]),
                                  predicted_answer=r["predicted"],
                                  is_adversarial=r["is_adversarial"])
                if res.judged:
                    r["correct"], r["judged"], r["judge_reason"] = res.correct, True, res.reason
                    r["strict_rejudged"] = True
                    r["judge_model"] = args.judge_model
                elif args.rejudge_strict:
                    # An old judge's verdict must not stand in for a failed re-grade.
                    r["correct"], r["judged"], r["judge_reason"] = False, False, res.reason

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_j, r) for r in todo]
                futures += [pool.submit(run_strict, r) for r in retry]
                for i, f in enumerate(as_completed(futures), 1):
                    f.result()
                    if i % 100 == 0 or i == len(futures):
                        print(f"  ... {i}/{len(futures)} judged")

    with open(scored_path, "w", encoding="utf-8") as fh:
        for r in sorted(rows, key=lambda x: (x["sample_id"], x["q_idx"])):
            slim = {k: v for k, v in r.items() if k != "retrieval_metadata"}
            fh.write(json.dumps(slim, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    summary["judge_model"] = args.judge_model if args.judge else None
    summary["official_judge_model"] = (
        MEM0_OFFICIAL_JUDGE if any("j_official" in r for r in rows) else None
    )
    summary["series_judge_model"] = SERIES_JUDGE if any("j_series" in r for r in rows) else None
    summary["runs"] = args.runs
    (out_dir / "scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary, args.judge_model if args.judge or summary["j_mem0_judged"] else None)
    print(f"\nscored rows: {scored_path}\nscores:      {out_dir / 'scores.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
