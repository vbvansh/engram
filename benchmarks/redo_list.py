"""List the LoCoMo questions that still need an answer, for a re-ask with --questions.

A question needs a re-ask when no run has a row for it (the run stopped before
it) or when its newest row is a failure: "(query-error ...)", "The answer
generator is temporarily unavailable...", "No verified answer was produced.",
"I can answer only part of that..." or an empty answer. When the same question
is in several runs, the newest rows file wins (as in merge_results / score).

    python benchmarks/redo_list.py benchmarks/results/q-ctx1cl/task-*/locomo-* --out redo.txt
    python benchmarks/redo_list.py <runs> --conv-idx 3 --out redo_task4.txt   # one conversation
    python benchmarks/redo_list.py <runs> --questions benchmarks/probes/model_check.txt

Output: one "conv-id:q_idx" per line (the --questions format of run_locomo.py,
also of older versions), grouped under whole-line "#" comments saying why
(no comments after a question: run_locomo cannot read those); a summary goes to stderr. Exit code 0 also
when nothing is left (then the list has only comments).
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import load_locomo  # noqa: E402
from merge_results import load_rows  # noqa: E402

FAILURE_MARKS = (
    "(query-error",
    "temporarily unavailable",
    "no verified answer was produced",
    "i can answer only part",
)


def failure_reason(predicted: str | None) -> str | None:
    text = (predicted or "").strip()
    if not text:
        return "empty answer"
    low = text.lower()
    for mark in FAILURE_MARKS:
        if mark in low:
            return f"failed: {mark.strip('(')}"
    return None


def read_selection(path: str) -> set[tuple[str, int]]:
    keys = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            conv, _, q = line.rpartition(":")
            keys.add((conv.strip(), int(q)))
    return keys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders (globs allowed)")
    p.add_argument("--data", default="benchmarks/data/locomo10.json")
    p.add_argument("--conv-idx", type=int, action="append", default=None,
                   help="only these conversation indexes (0 = conv-26); repeatable")
    p.add_argument("--questions", default=None, help="only the questions in this list")
    p.add_argument("--out", default=None, help="write the list here (default: stdout)")
    args = p.parse_args(argv)

    run_dirs: list[str] = []
    for pattern in args.runs:
        run_dirs.extend(sorted(glob.glob(pattern)) or [pattern])
    rows = {(r.get("sample_id"), int(r.get("q_idx"))): r for r in load_rows(run_dirs)}

    selected = read_selection(args.questions) if args.questions else None
    wanted: list[tuple[str, int]] = []
    for idx, conv in enumerate(load_locomo(args.data)):
        if args.conv_idx is not None and idx not in args.conv_idx:
            continue
        for q in range(len(conv.qa)):
            key = (conv.sample_id, q)
            if selected is None or key in selected:
                wanted.append(key)

    groups: dict[str, list[str]] = {}
    for key in wanted:
        row = rows.get(key)
        reason = "missing (no answer row)" if row is None else failure_reason(row.get("predicted"))
        if reason:
            groups.setdefault(reason, []).append(f"{key[0]}:{key[1]}")
    missing = len(groups.get("missing (no answer row)", []))
    failed = sum(len(v) for k, v in groups.items() if not k.startswith("missing"))
    lines = [f"# redo list from {len(run_dirs)} run folder(s); {len(wanted)} questions checked"]
    for reason, keys in groups.items():
        lines.append(f"# {reason}: {len(keys)}")
        lines.extend(keys)
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    print(f"checked {len(wanted)} questions in {len(run_dirs)} run folder(s): "
          f"{missing} missing, {failed} failed -> {missing + failed} to re-ask"
          + (f" (list: {args.out})" if args.out else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
