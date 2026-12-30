"""Ask LoCoMo without Engram: whole conversation or plain search as the "memory".

Two baselines every memory system must beat, and the answer half of the shared
benchmark OmniMemEval, so that found memories of any system can be scored in it.

--memory   full         the whole conversation, no memory system
           rag          plain search: the message pairs closest in meaning to the
                        question (Engram's embedding model), up to --rag-tokens
           <file.jsonl> memories found earlier (export_contexts.py)
--protocol official     like our Engram runs: LoCoMo's own format, all questions
                        (1,986), Engram's answer model and short-answer instruction.
                        Writes rows.jsonl; grade it with score_locomo.py --judge
                        --official-judge --series-judge (nothing is judged here).
           shared       OmniMemEval's setup: its answer and judge prompts, answers by
                        gpt-4.1-mini-2025-04-14, judge gpt-4o-mini-2024-07-18, both at
                        temperature 0, categories 1-4 (1,540). Both models shut down
                        on 2027-01-14.

    python benchmarks/run_baselines.py --memory full --protocol official --out benchmarks/results/<name>
    python benchmarks/run_baselines.py --memory <contexts.jsonl> \
        --protocol shared --out <folder>
    python benchmarks/run_baselines.py --summary <folder>          # shared: print the table row

Re-running with the same --out continues: answered questions are kept.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from envfile import find_env_value, load_env_file  # noqa: E402
from loader import load_locomo  # noqa: E402
from run_locomo import _dated, _session_pairs, official_instructions  # noqa: E402
from shared_prompts import (  # noqa: E402
    JUDGE_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    LOCOMO_ANSWER_PROMPT,
)

SHARED_ANSWER_MODEL = "gpt-4.1-mini-2025-04-14"
SHARED_JUDGE_MODEL = "gpt-4o-mini-2024-07-18"
# Engram's evidence for one LoCoMo question is about this long on average
# (names + keyword search, 2026-12-30), so both get the same room.
RAG_TOKENS = 3900
_LABEL = re.compile(r'\{\s*"label"\s*:\s*["\']([^"\']*)["\']\s*\}')  # as in OmniMemEval


def pair_texts(conv) -> list[str]:
    """The conversation as dated message pairs: exactly the text Engram stores from."""
    return ["\n".join(_dated(t) for t in (user, asst) if t is not None)
            for _session, user, asst in _session_pairs(conv)]


def pick_by_budget(ranked: list[str], budget: int, count) -> list[str]:
    """The best texts that fit into `budget` tokens (always at least one)."""
    picked, used = [], 0
    for text in ranked:
        size = count(text)
        if picked and used + size > budget:
            break
        picked.append(text)
        used += size
    return picked


class Memory:
    """Gives the text a question may be answered from."""

    def __init__(self, kind: str, rag_tokens: int) -> None:
        self.kind, self.rag_tokens, self._pairs = kind, rag_tokens, {}
        self._found: dict[tuple[str, int], str] = {}
        if kind == "rag":
            from engram.config import load_config
            from engram.models.embeddings import EmbeddingService

            self._embed = EmbeddingService.get(load_config("config.local.yaml").gating)
        elif kind != "full":
            for line in Path(kind).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._found[(row["sample_id"], row["q_idx"])] = row["context"]

    def prepare(self, conv) -> None:
        texts = pair_texts(conv)
        vectors = None
        if self.kind == "rag":
            import numpy as np

            vectors = np.array([self._embed.embed(t) for t in texts])
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        self._pairs[conv.sample_id] = (texts, vectors)

    def context(self, conv, q_idx: int, question: str) -> str:
        if self.kind == "full":
            return "\n\n".join(self._pairs[conv.sample_id][0])
        if self.kind == "rag":
            import numpy as np

            from engram import tokens

            texts, vectors = self._pairs[conv.sample_id]
            order = np.argsort(-(vectors @ np.array(self._embed.embed(question))))
            return "\n\n".join(pick_by_budget([texts[i] for i in order], self.rag_tokens,
                                              tokens.count_tokens))
        return self._found[(conv.sample_id, q_idx)]


class Official:
    """Engram's own answer step (model, instruction, reply format) on a given text."""

    def __init__(self) -> None:
        from engram.config import load_config
        from engram.models.providers import build_frontier_provider
        from engram.retrieval.orchestrator import _SHORT_ANSWER_SYSTEM

        cfg = load_config("config.local.yaml")
        self.system, self.model = _SHORT_ANSWER_SYSTEM, cfg.frontier_llm.model_path
        self.frontier = build_frontier_provider(cfg.frontier_llm)

    def answer(self, conv, q_idx: int, probe, context: str) -> dict:
        extra = official_instructions(probe, f"{conv.sample_id}:{q_idx}")
        verdict = self.frontier.answer(
            system_prompt=self.system, msc=f"## Memory\n{context}",
            user_query=f"{probe.question} {extra}" if extra else probe.question,
            allow_need_more=False,
        )
        return {"predicted": (verdict.answer or "").strip() or "No information available.",
                "answer_instructions": extra, "prompt_tokens": verdict.tokens_in,
                # Not graded yet: score_locomo.py --judge grades rows marked like this.
                "correct": False, "judged": False, "judge_reason": "not judged yet"}


class Shared:
    """OmniMemEval's answer and judge calls."""

    def __init__(self) -> None:
        import openai

        self.model = SHARED_ANSWER_MODEL
        self.client = openai.OpenAI(api_key=find_env_value("OPENAI_API_KEY"), max_retries=5,
                                    timeout=120)

    def _chat(self, model: str, messages: list[dict]):
        reply = self.client.chat.completions.create(model=model, messages=messages, temperature=0)
        return reply.choices[0].message.content or "", reply.usage

    def answer(self, conv, q_idx: int, probe, context: str) -> dict:
        # Both speakers share one memory: OmniMemEval's text for that case.
        shared = (f"Shared memories from conversation between {conv.speaker_a} and "
                  f"{conv.speaker_b}:\n\n{context.strip()}")
        prompt = LOCOMO_ANSWER_PROMPT.format(context=shared, question=probe.question)
        answer, usage = self._chat(self.model, [{"role": "user", "content": prompt}])
        verdict, _ = self._chat(SHARED_JUDGE_MODEL, [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_PROMPT.format(
                question=probe.question, golden_answer=probe.answer, response=answer)},
        ])
        label = _LABEL.search(verdict)
        if label is None:
            raise ValueError(f"no label in the judge's reply: {verdict[:200]}")
        return {"predicted": answer, "correct": label.group(1).strip().lower() == "correct",
                "judged": True, "judge_reason": verdict[:500], "prompt_tokens": usage.prompt_tokens}


def print_summary(folder: str) -> int:
    rows = [json.loads(x) for f in sorted(Path(folder).glob("**/rows.jsonl"))
            for x in f.read_text(encoding="utf-8").splitlines()]
    if not rows:
        print("no rows found", file=sys.stderr)
        return 1
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category_name"]].append(bool(r["correct"]))
    share = {c: 100 * sum(v) / len(v) for c, v in by_cat.items()}
    tokens = sum(r["prompt_tokens"] or 0 for r in rows) / len(rows)
    print(f"{folder}: {len(rows)} questions (OmniMemEval's table has 1,540)")
    for cat in ("single_hop", "multi_hop", "temporal", "open_domain"):
        if by_cat[cat]:
            print(f"  {cat:12} {share[cat]:6.2f}  ({len(by_cat[cat])})")
    print(f"  {'overall':12} {100 * sum(bool(r['correct']) for r in rows) / len(rows):6.2f}")
    print(f"  context tokens per question {tokens:,.0f}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="LoCoMo baselines and the shared answer protocol.")
    p.add_argument("--memory", default="full", help="full, rag, or a file of found memories")
    p.add_argument("--protocol", choices=("official", "shared"), default="official")
    p.add_argument("--out", help="folder for rows.jsonl")
    p.add_argument("--start-conv", type=int, default=0)
    p.add_argument("--limit-convs", type=int, default=0, help="0 = all")
    p.add_argument("--limit-questions", type=int, default=0, help="per conversation, 0 = all")
    p.add_argument("--rag-tokens", type=int, default=RAG_TOKENS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--data", default="benchmarks/data/locomo10.json")
    p.add_argument("--summary", metavar="FOLDER", help="only print the scores of a shared run")
    args = p.parse_args()
    if args.summary:
        return print_summary(args.summary)
    if not args.out:
        p.error("--out is required")
    load_env_file()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        done = {(r["sample_id"], r["q_idx"]) for r in
                map(json.loads, rows_path.read_text(encoding="utf-8").splitlines())}
    memory = Memory(args.memory, args.rag_tokens)
    step = Official() if args.protocol == "official" else Shared()
    print(f"memory={args.memory} protocol={args.protocol} answers={step.model} "
          f"already answered={len(done)} -> {rows_path}", flush=True)

    convs = list(enumerate(load_locomo(args.data)))[args.start_conv:]
    failed = 0
    with open(rows_path, "a", encoding="utf-8") as fh:
        for c_idx, conv in convs[: args.limit_convs or None]:
            todo = [(i, q) for i, q in enumerate(conv.qa)
                    if args.protocol == "official" or not q.is_adversarial]
            todo = [x for x in todo[: args.limit_questions or None]
                    if (conv.sample_id, x[0]) not in done]
            if not todo:
                continue
            memory.prepare(conv)

            def ask(item, conv=conv, c_idx=c_idx) -> dict:
                q_idx, probe = item
                context = memory.context(conv, q_idx, probe.question)
                started = time.monotonic()
                result = step.answer(conv, q_idx, probe, context)
                return {"conv_idx": c_idx, "sample_id": conv.sample_id, "q_idx": q_idx,
                        "question": probe.question, "category": probe.category,
                        "category_name": probe.category_name,
                        "is_adversarial": probe.is_adversarial, "gold": probe.answer,
                        "evidence": probe.evidence, "answer_mode": "llm",
                        "total_context_tokens": result["prompt_tokens"],
                        "query_s": round(time.monotonic() - started, 1), **result}

            started, answered = time.monotonic(), 0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(ask, item) for item in todo]):
                    try:
                        row = future.result()
                    except Exception as err:  # keep the others; a re-run asks this one again
                        failed += 1
                        print(f"  ! question failed: {type(err).__name__}: {str(err)[:200]}")
                        continue
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    answered += 1
            print(f"[conv {c_idx}] {conv.sample_id}: {answered}/{len(todo)} answered in "
                  f"{time.monotonic() - started:.0f}s", flush=True)
    (out / "summary.json").write_text(json.dumps(
        {"config": {"memory": args.memory, "protocol": args.protocol, "answer_model": step.model,
                    "rag_tokens": args.rag_tokens if args.memory == "rag" else None}}, indent=2),
        encoding="utf-8")
    if failed:
        print(f"! {failed} question(s) failed: run the same command again to ask only those")
        return 1
    return print_summary(args.out) if args.protocol == "shared" else 0


if __name__ == "__main__":
    raise SystemExit(main())
