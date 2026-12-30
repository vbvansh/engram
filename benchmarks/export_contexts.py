"""Save what Engram finds for every LoCoMo question, without writing an answer.

Runs Engram's planning and search inside this process against a stored tenant and
writes the evidence text that Engram's answer model would read. Used to score Engram
in the shared benchmark, where every system hands over its found memories and the same
answer model answers (run_baselines.py --protocol shared). Categories 1-4 only.

    python benchmarks/export_contexts.py --reuse-tenant "locomo-<store>-c{conv}" \
        --start-conv 0 --limit-convs 1 --out benchmarks/results/<name>/contexts-0.jsonl

Needs the running stack (PostgreSQL, Neo4j) and the settings of config.local.yaml.
"""

from __future__ import annotations

import argparse
import contextvars
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from loader import load_locomo  # noqa: E402

from engram.config import load_config  # noqa: E402
from engram.deps import build_state, make_orchestrator_context  # noqa: E402
from engram.models.frontier import FrontierLLMProvider, FrontierVerdict  # noqa: E402
from engram.retrieval.orchestrator import run_query  # noqa: E402
from engram.tenancy import Tenant, set_current_tenant  # noqa: E402

_START, _END = "## Verified canonical memory\n", "\n\n## User query\n"
_seen = threading.local()


class _Recorder(FrontierLLMProvider):
    """Keeps the text Engram prepared for its answer model."""

    def answer(self, *, system_prompt, msc, user_query, allow_need_more=True):
        _seen.msc = msc
        return FrontierVerdict(verdict="ANSWER", answer="-")


def evidence_text(msc: str) -> str:
    """Only the memories: without Engram's own notes and the repeated question."""
    if _START not in msc:
        return ""
    return msc.split(_START, 1)[1].rsplit(_END, 1)[0].strip()


def main() -> int:
    p = argparse.ArgumentParser(description="Export the memories Engram finds per question.")
    p.add_argument("--reuse-tenant", required=True, help='for example "locomo-e034-c{conv}"')
    p.add_argument("--start-conv", type=int, default=0)
    p.add_argument("--limit-convs", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--data", default="benchmarks/data/locomo10.json")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = load_config(os.environ.get("ENGRAM_CONFIG_PATH") or "config.local.yaml")
    ctx = make_orchestrator_context(build_state(cfg))
    ctx.frontier = _Recorder()
    print(f"search settings: {cfg.retrieval.model_dump()} planner: {cfg.core_model.model_path}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    empty = 0
    with open(out, "w", encoding="utf-8") as fh:
        convs = list(enumerate(load_locomo(args.data)))[args.start_conv:]
        for c_idx, conv in convs[: args.limit_convs or None]:
            tenant = args.reuse_tenant.replace("{conv}", str(c_idx))

            def find(item, tenant=tenant) -> tuple[int, str, str]:
                q_idx, probe = item

                def inner():
                    set_current_tenant(Tenant(tenant_id=tenant, display_name=tenant))
                    _seen.msc = ""
                    result = run_query(ctx, session_id=None, query=probe.question,
                                       answer_style="short")
                    return evidence_text(_seen.msc), result.retrieval_metadata.retrieval_route

                return (q_idx, probe.question, *contextvars.Context().run(inner))

            todo = [(i, q) for i, q in enumerate(conv.qa) if not q.is_adversarial]
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for q_idx, question, context, route in pool.map(find, todo):
                    empty += not context
                    fh.write(json.dumps({"sample_id": conv.sample_id, "q_idx": q_idx,
                                         "question": question, "route": route,
                                         "context": context}, ensure_ascii=False) + "\n")
            print(f"[conv {c_idx}] {conv.sample_id} tenant={tenant}: {len(todo)} questions",
                  flush=True)
    print(f"done -> {out} ({empty} question(s) without any memory)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
