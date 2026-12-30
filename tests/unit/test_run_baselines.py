"""The baselines must see the same text Engram stores, and the shared rules unchanged."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import run_baselines as rb  # noqa: E402
from export_contexts import evidence_text  # noqa: E402
from loader import Conversation, QAProbe, Turn  # noqa: E402


def _conversation() -> Conversation:
    when = "2023-05-08T13:56:00"
    turns = [Turn("Caroline", "I adopted a cat.", "D1:1", 1, when),
             Turn("Melanie", "Lovely!", "D1:2", 1, when),
             Turn("Caroline", "Her name is Luna.", "D1:3", 1, when)]
    return Conversation("conv-x", "Caroline", "Melanie", turns, [])


def test_the_whole_conversation_is_dated_and_complete():
    conv = _conversation()
    memory = rb.Memory("full", 0)
    memory.prepare(conv)
    text = memory.context(conv, 0, "What is the cat's name?")
    assert text.count("[2023-05-08T13:56:00]") == 3
    assert "Caroline: I adopted a cat." in text and "Caroline: Her name is Luna." in text


def test_plain_search_stays_within_its_token_budget():
    def words(text: str) -> int:
        return len(text.split())

    assert rb.pick_by_budget(["a b c", "d e", "f"], 5, words) == ["a b c", "d e"]
    assert rb.pick_by_budget(["a b c", "d"], 1, words) == ["a b c"]  # never empty


def test_shared_answers_use_the_original_prompts_and_label_rule(monkeypatch):
    step = rb.Shared.__new__(rb.Shared)
    step.model, calls = rb.SHARED_ANSWER_MODEL, []

    def chat(model, messages):
        calls.append((model, messages))
        reply = "Luna" if model == rb.SHARED_ANSWER_MODEL else 'Same name. {"label": "CORRECT"}'
        return reply, type("Usage", (), {"prompt_tokens": 7})

    monkeypatch.setattr(step, "_chat", chat)
    probe = QAProbe("What is the cat's name?", "Luna", 4, [], False)
    row = step.answer(_conversation(), 0, probe, "the cat is called Luna")
    assert row["correct"] and row["predicted"] == "Luna" and row["prompt_tokens"] == 7
    prompt = calls[0][1][0]["content"]
    assert "Shared memories from conversation between Caroline and Melanie:" in prompt
    assert [m["role"] for m in calls[1][1]] == ["system", "user"]


def test_exported_memories_leave_out_engrams_own_notes():
    msc = ("## Retrieval assessment\nstate: ANSWERABLE\n\n## Verified canonical memory\n"
           "content: a cat\n\n## User query\nWhat pet?")
    assert evidence_text(msc) == "content: a cat"
    assert evidence_text("") == ""
