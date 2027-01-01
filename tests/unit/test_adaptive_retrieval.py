"""Focused tests for canonical adaptive retrieval boundaries."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from engram.config import EngramConfig
from engram.models.core import CompletionResult, CoreModelProvider
from engram.models.frontier import FrontierLLMProvider, FrontierVerdict
from engram.retrieval import messages as _messages
from engram.retrieval.context import ContextBuilder
from engram.retrieval.domain import (
    AnswerabilityState,
    RetrievalCandidate,
    RetrievalPlan,
    RetrievalRoute,
    TemporalKind,
    TemporalScope,
    VerifiedEvidence,
)
from engram.retrieval.evidence import CanonicalVerifier, EvidenceGate
from engram.retrieval.orchestrator import (
    OrchestratorContext,
    _rank_and_limit_semantic_evidence,
    run_query,
)
from engram.retrieval.planner import AdaptivePlanner
from engram.storage.memory_repository import MemoryClaim
from engram.tokens import count_tokens
from tests.integration.providers import DeterministicCoreProvider, DeterministicEmbeddingService


class RecordingFrontier(FrontierLLMProvider):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def answer(
        self,
        *,
        system_prompt: str,
        msc: str,
        user_query: str,
        allow_need_more: bool = True,
    ) -> FrontierVerdict:
        del system_prompt, user_query, allow_need_more
        self.calls.append(msc)
        return FrontierVerdict(verdict="ANSWER", answer="verified answer")


class CountingCore(CoreModelProvider):
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, **_kwargs: Any) -> CompletionResult:
        self.calls += 1
        return CompletionResult(output={}, raw_text="{}")


def _cfg() -> EngramConfig:
    return EngramConfig.model_validate(
        {
            "api": {"api_key": "test-key"},
            "core_model": {"provider": "openai_responses", "api_key": "x"},
            "frontier_llm": {"provider": "openai_responses", "api_key": "x"},
            "event_ledger": {"dsn": "postgresql://test:test/test"},
            "session_cache": {"backend": "memory"},
            "knowledge_graph": {"backend": "memory", "writer_password": "x"},
        }
    )


def _canonical_claim(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "tenant_id": "_default",
        "memory_id": "memory-angie",
        "claim_id": "claim-role",
        "subject_id": "entity-angie",
        "predicate": "has_role",
        "object_value": "Director",
        "object_type": "string",
        "status": "ACTIVE",
        "claim_confidence": 0.95,
        "canonical_revision": 4,
        "text": "Angie is a Director.",
        "evidence_ids": ["evidence-1"],
        "canonical": True,
    }
    row.update(overrides)
    return row


class DirectRepository:
    def __init__(self) -> None:
        self.calls: list[RetrievalRoute] = []

    def retrieve(self, *, route: RetrievalRoute, **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        self.calls.append(route)
        if route is RetrievalRoute.L1:
            return [_canonical_claim()]
        return []


class UnavailableRepository:
    def retrieve(self, **_kwargs: Any) -> list[dict[str, Any]]:
        raise ConnectionError("PostgreSQL is unavailable")


class DiscoveryRepository:
    def __init__(self) -> None:
        self.hydrate_calls = 0

    def hydrate(
        self, *, candidates: list[RetrievalCandidate], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del kwargs
        self.hydrate_calls += 1
        assert candidates[0].memory_id == "memory-angie"
        return [_canonical_claim()]


class StaleProjectionRepository:
    def hydrate(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return [_canonical_claim(projected_revision=2, canonical_revision=4)]


class TypedHistoryRepository:
    entity_id = UUID("11111111-1111-1111-1111-111111111111")
    version_id = UUID("22222222-2222-2222-2222-222222222222")

    def resolve_aliases(self, **_kwargs: Any) -> list[Any]:
        return [SimpleNamespace(entity_id=self.entity_id)]

    def get_claim_history(self, **_kwargs: Any) -> list[Any]:
        return []

    def get_versions(self, **_kwargs: Any) -> list[Any]:
        return [
            SimpleNamespace(
                id=self.version_id,
                body="Angie's historical profile version.",
                abstract="Historical Angie profile.",
                asserted_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                valid_from=None,
                valid_until=None,
                provenance={"source": "test"},
            )
        ]

    def get_current_state(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            node=SimpleNamespace(revision=2, status="ACTIVE"),
            current_version=None,
        )

    def get_evidence(self, **_kwargs: Any) -> list[Any]:
        return [SimpleNamespace(id="evidence-version")]

    def get_history(self, **_kwargs: Any) -> Any:
        raise AssertionError("generic get_history must not run before UUID resolution")


class RecentRepository:
    def resolve_aliases(self, **_kwargs: Any) -> list[Any]:
        return []

    def get_recent_states(self, **_kwargs: Any) -> list[Any]:
        return [
            SimpleNamespace(
                node=SimpleNamespace(
                    id=UUID("33333333-3333-3333-3333-333333333333"),
                    revision=1,
                    status="ACTIVE",
                ),
                current_version=SimpleNamespace(
                    body="A recent verified episode.",
                    abstract="Recent episode.",
                    asserted_at=datetime.now(timezone.utc),
                    valid_from=None,
                    valid_until=None,
                ),
                evidence=(SimpleNamespace(id="evidence-recent"),),
            )
        ]


class AmbiguousAliasRepository:
    def resolve_aliases(self, **_kwargs: Any) -> list[Any]:
        return [
            SimpleNamespace(entity_id=UUID("44444444-4444-4444-4444-444444444444")),
            SimpleNamespace(entity_id=UUID("55555555-5555-5555-5555-555555555555")),
        ]


class AsOfRepository:
    entity_id = UUID("66666666-6666-6666-6666-666666666666")
    claim_id = UUID("77777777-7777-7777-7777-777777777777")

    def __init__(self) -> None:
        self.as_of_calls = 0
        self.include_historical = False

    def resolve_aliases(self, *, include_historical: bool = False, **_kwargs: Any) -> list[Any]:
        self.include_historical = include_historical
        return [SimpleNamespace(entity_id=self.entity_id)]

    def get_current_claims(self, **_kwargs: Any) -> list[Any]:
        raise AssertionError("as-of retrieval must not read current-only claims")

    def get_claims_as_of(self, **_kwargs: Any) -> list[Any]:
        self.as_of_calls += 1
        return [
            SimpleNamespace(
                id=self.claim_id,
                tenant_id="_default",
                subject_id=self.entity_id,
                predicate="HAS_ROLE",
                object_value="Engineer",
                object_entity_id=None,
                object_type="ROLE",
                confidence=0.95,
                status="SUPERSEDED",
                asserted_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
                valid_from=datetime(2020, 1, 1, tzinfo=timezone.utc),
                valid_until=datetime(2022, 1, 1, tzinfo=timezone.utc),
            )
        ]

    def get_current_state(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            node=SimpleNamespace(revision=2, status="ACTIVE", canonical_uri="mem://test"),
            current_version=None,
        )

    def get_evidence(self, **_kwargs: Any) -> list[Any]:
        return [SimpleNamespace(id="evidence-as-of")]


class TypedExactRepository:
    subject_id = UUID("88888888-8888-8888-8888-888888888888")
    object_id = UUID("99999999-9999-9999-9999-999999999999")
    claim_id = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")

    def resolve_aliases(self, **_kwargs: Any) -> list[Any]:
        return [SimpleNamespace(entity_id=self.subject_id)]

    def get_current_claims(self, **_kwargs: Any) -> list[Any]:
        return [
            SimpleNamespace(
                id=self.claim_id,
                tenant_id="_default",
                subject_id=self.subject_id,
                predicate="WORKS_AT",
                object_value=None,
                object_entity_id=self.object_id,
                object_type="ENTITY",
                confidence=0.95,
                status="ACTIVE",
                asserted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                valid_from=None,
                valid_until=None,
            )
        ]

    def get_current_state(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            node=SimpleNamespace(
                revision=2,
                status="ACTIVE",
                canonical_uri="mem://memory/88888888-8888-8888-8888-888888888888",
                canonical_name="Atul Singh",
            ),
            current_version=SimpleNamespace(
                body="Atul Singh works at 63moons.",
                abstract="Atul works at 63moons.",
            ),
        )

    def get_memory(self, memory_id: UUID, **_kwargs: Any) -> Any:
        assert memory_id == self.object_id
        return SimpleNamespace(canonical_name="63moons")

    def get_evidence(self, **_kwargs: Any) -> list[Any]:
        return [SimpleNamespace(id="evidence-exact")]


class TypedNeighborRepository:
    anchor_id = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
    episode_id = UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")

    def resolve_aliases(self, **_kwargs: Any) -> list[Any]:
        return [SimpleNamespace(entity_id=self.anchor_id)]

    def get_neighbor_states(self, **_kwargs: Any) -> list[Any]:
        return [self.get_current_state(memory_id=self.episode_id)]

    def get_current_state(self, *, memory_id: UUID, **_kwargs: Any) -> Any:
        assert memory_id == self.episode_id
        return SimpleNamespace(
            node=SimpleNamespace(
                id=self.episode_id,
                revision=1,
                status="ACTIVE",
                canonical_name="Release answer episode",
            ),
            current_version=SimpleNamespace(
                body="The release contains validation fixes and improved checks.",
                abstract="Release changes.",
                asserted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
            claims=(),
            evidence=(SimpleNamespace(id="evidence-neighbor"),),
        )


class NeoDiscovery:
    def vector_search(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"memory_id": "memory-angie", "claim_id": "claim-role", "score": 0.99}]


class UriOnlyNeo:
    def vector_search(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"source_uri": "mem://legacy/angie.md", "score": 0.99}]


def _context(repo: Any, frontier: RecordingFrontier, *, neo: Any = None) -> OrchestratorContext:
    return OrchestratorContext(
        cfg=_cfg(),
        fs=None,
        neo4j=neo,
        core=DeterministicCoreProvider(),
        frontier=frontier,
        embed=DeterministicEmbeddingService(),
        memory_repository=repo,
    )


def test_current_fact_routes_directly_to_l1_and_stops() -> None:
    repo = DirectRepository()
    frontier = RecordingFrontier()
    result = run_query(
        _context(repo, frontier),
        session_id=None,
        query="What is Angie's current role?",
    )

    assert repo.calls == [RetrievalRoute.L1]
    assert result.answerability_state == AnswerabilityState.ANSWERABLE.value
    assert result.retrieval_metadata.levels_visited == ["L0", "L1"]
    assert result.retrieval_metadata.routes_attempted == ["L1"]
    assert "claim_confidence: 0.950" in frontier.calls[0]
    assert "retrieval_score" not in frontier.calls[0]


def test_postgres_unavailable_never_falls_back_to_unverified_projection() -> None:
    frontier = RecordingFrontier()
    result = run_query(
        _context(UnavailableRepository(), frontier, neo=NeoDiscovery()),
        session_id=None,
        query="What is Angie's current role?",
    )

    assert result.answerability_state == AnswerabilityState.INSUFFICIENT_EVIDENCE.value
    assert result.retrieval_metadata.stop_reason == "canonical-memory-repository-unavailable"
    assert result.retrieval_metadata.total_context_tokens == 0
    assert result.retrieval_metadata.answer_mode == "evidence-terminal"
    assert "temporarily unavailable" in result.answer.lower()
    assert frontier.calls == []


def test_neo4j_candidate_requires_repository_hydration() -> None:
    repo = DiscoveryRepository()
    frontier = RecordingFrontier()
    result = run_query(
        _context(repo, frontier, neo=NeoDiscovery()),
        session_id=None,
        query="Who is connected to Angie?",
    )

    assert repo.hydrate_calls == 1
    assert result.answerability_state == AnswerabilityState.ANSWERABLE.value
    assert result.retrieval_metadata.candidates_discovered == 1
    assert len(result.verified_evidence) == 1
    assert frontier.calls


def test_stale_neo4j_candidate_is_rejected_after_postgres_hydration() -> None:
    frontier = RecordingFrontier()
    result = run_query(
        _context(StaleProjectionRepository(), frontier, neo=NeoDiscovery()),
        session_id=None,
        query="Who is connected to Angie?",
    )

    assert result.answerability_state == AnswerabilityState.INSUFFICIENT_EVIDENCE.value
    assert frontier.calls == []


def test_l4_uses_resolved_postgres_versions_instead_of_generic_history_probe() -> None:
    frontier = RecordingFrontier()
    result = run_query(
        _context(TypedHistoryRepository(), frontier),
        session_id=None,
        query="Tell me Angie's history.",
    )

    assert result.retrieval_metadata.routes_attempted == ["L4"]
    assert "historical profile version" in frontier.calls[0]


def test_recent_query_reads_postgres_episodes_without_semantic_search() -> None:
    frontier = RecordingFrontier()
    result = run_query(
        _context(RecentRepository(), frontier, neo=NeoDiscovery()),
        session_id=None,
        query="What happened recently?",
    )

    assert result.retrieval_metadata.routes_attempted == ["L1"]
    assert result.retrieval_metadata.candidates_discovered == 1
    assert "recent verified episode" in frontier.calls[0].lower()


def _recent_plan(now: datetime) -> RetrievalPlan:
    return RetrievalPlan(
        query="What did Melanie paint recently?",
        intent="recent_context",
        primary_route="L1",
        routes=["L1", "L2"],
        temporal_scope=TemporalScope(
            kind=TemporalKind.RECENT, since=now - timedelta(days=10), until=now, days=10
        ),
    )


def _is_recent(plan: RetrievalPlan, **dates: Any) -> bool:
    candidate = RetrievalCandidate.from_row(_canonical_claim(**dates), canonical=True)
    return bool(CanonicalVerifier().verify([candidate], plan=plan, tenant_id="_default"))


def test_an_old_dated_event_is_not_recent() -> None:
    now = datetime.now(timezone.utc)
    plan = _recent_plan(now)

    # "Completed a painting on 17 July 2023" has no end date, but it happened
    # long before the recent window, so it must not answer "recently".
    assert not _is_recent(
        plan,
        valid_from=datetime(2023, 7, 17, tzinfo=timezone.utc),
        asserted_at=datetime(2023, 7, 17, 13, 0, tzinfo=timezone.utc),
    )


def test_recent_means_it_happened_was_said_or_ended_inside_the_window() -> None:
    now = datetime.now(timezone.utc)
    plan = _recent_plan(now)
    old = datetime(2023, 1, 1, tzinfo=timezone.utc)

    assert _is_recent(plan, valid_from=now - timedelta(days=2))
    assert _is_recent(plan, valid_from=None, asserted_at=now - timedelta(days=1))
    assert _is_recent(plan, valid_from=old, valid_until=now - timedelta(days=3))
    assert not _is_recent(plan, valid_from=None, asserted_at=old)


def test_ambiguous_alias_requires_disambiguation_instead_of_arbitrary_entity() -> None:
    frontier = RecordingFrontier()
    result = run_query(
        _context(AmbiguousAliasRepository(), frontier),
        session_id=None,
        query="What is Alex Smith's current role?",
    )

    assert result.answerability_state == AnswerabilityState.INSUFFICIENT_EVIDENCE.value
    assert result.retrieval_metadata.stop_reason == "ambiguous-entity-reference"
    assert "identifying context" in result.answer
    assert frontier.calls == []


def test_uri_only_discovery_is_insufficient_and_frontier_is_not_called() -> None:
    repo = DiscoveryRepository()
    frontier = RecordingFrontier()
    result = run_query(
        _context(repo, frontier, neo=UriOnlyNeo()),
        session_id=None,
        query="Who is connected to Angie?",
    )

    # There is no stable memory/claim ID to hydrate; the repository is never
    # allowed to turn a legacy URI hit into factual context.
    assert repo.hydrate_calls == 0
    assert result.answerability_state == AnswerabilityState.INSUFFICIENT_EVIDENCE.value
    assert frontier.calls == []


class PromptFrontier(RecordingFrontier):
    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[tuple[str, str]] = []

    def answer(
        self, *, system_prompt: str, msc: str, user_query: str, allow_need_more: bool = True
    ) -> FrontierVerdict:
        self.prompts.append((system_prompt, user_query))
        return super().answer(
            system_prompt=system_prompt, msc=msc, user_query=user_query,
            allow_need_more=allow_need_more,
        )


def test_short_answer_style_changes_only_the_answer_step() -> None:
    plain, short = PromptFrontier(), PromptFrontier()
    asked = run_query(_context(RecentRepository(), plain, neo=NeoDiscovery()),
                      session_id=None, query="What happened recently?")
    shaped = run_query(
        _context(RecentRepository(), short, neo=NeoDiscovery()),
        session_id=None,
        query="What happened recently?",
        answer_style="short",
        answer_instructions="Select the correct answer: (a) a party (b) a trip.",
    )

    system, user_query = short.prompts[0]
    assert "short phrase" in system and "short phrase" not in plain.prompts[0][0]
    # Like LoCoMo's official prompt: no instruction to refuse when unsure.
    assert "No information available" not in system
    # E022 wording rules: lists, yes/no, bare dates (only without options).
    assert "separated by commas" in system and "only Yes or No" in system
    assert "without relative words" in system
    assert user_query == (
        "What happened recently? Select the correct answer: (a) a party (b) a trip."
    )
    # Memory search is the same: planning and routes ignore the answer wording.
    assert shaped.retrieval_metadata.routes_attempted == asked.retrieval_metadata.routes_attempted
    assert shaped.retrieval_metadata.l0_reason == asked.retrieval_metadata.l0_reason


def test_short_answer_style_says_no_information_available_without_evidence() -> None:
    frontier = RecordingFrontier()
    result = run_query(
        _context(DiscoveryRepository(), frontier, neo=UriOnlyNeo()),
        session_id=None,
        query="Who is connected to Angie?",
        answer_style="short",
    )

    assert result.answerability_state == AnswerabilityState.INSUFFICIENT_EVIDENCE.value
    assert result.answer == "No information available."
    assert frontier.calls == []


def test_temporal_verifier_rejects_claim_outside_as_of_point() -> None:
    plan = RetrievalPlan(
        query="role as of 2024-01-01",
        intent="current_fact",
        primary_route="L1",
        routes=["L1"],
        predicate_hint="has_role",
        temporal_scope=TemporalScope(
            kind=TemporalKind.AS_OF,
            as_of=datetime(2024, 1, 1, tzinfo=timezone.utc),
        ),
    )
    candidate = RetrievalCandidate.from_row(
        _canonical_claim(valid_from=datetime(2024, 2, 1, tzinfo=timezone.utc)),
        canonical=True,
    )
    verified = CanonicalVerifier().verify([candidate], plan=plan, tenant_id="_default")
    assert verified == []


def test_temporal_verifier_rejects_claim_asserted_after_as_of_point() -> None:
    plan = RetrievalPlan(
        query="role as of 2024-01-01",
        intent="current_fact",
        primary_route="L1",
        routes=["L1"],
        predicate_hint="HAS_ROLE",
        temporal_scope=TemporalScope(
            kind=TemporalKind.AS_OF,
            as_of=datetime(2024, 1, 1, tzinfo=timezone.utc),
        ),
    )
    candidate = RetrievalCandidate.from_row(
        _canonical_claim(
            valid_from=None,
            valid_until=None,
            asserted_at=datetime(2024, 2, 1, tzinfo=timezone.utc),
        ),
        canonical=True,
    )

    assert CanonicalVerifier().verify([candidate], plan=plan, tenant_id="_default") == []


def test_as_of_query_uses_historical_claim_read() -> None:
    repository = AsOfRepository()
    frontier = RecordingFrontier()

    result = run_query(
        _context(repository, frontier),
        session_id=None,
        query="What was Angie Jones's role as of 2021-01-01?",
    )

    assert repository.as_of_calls == 1
    assert repository.include_historical is True
    assert result.answerability_state == AnswerabilityState.ANSWERABLE.value
    assert "object_value: Engineer" in frontier.calls[0]


def test_exact_query_skips_model_planner_to_save_tokens() -> None:
    core = CountingCore()

    plan = AdaptivePlanner().plan("Who is Atul Singh's manager?", core=core)

    assert core.calls == 0
    assert plan.primary_route is RetrievalRoute.L1
    assert plan.predicate_hint == "HAS_MANAGER"
    assert "Atul Singh" in plan.entity_hints


def test_exact_current_claim_is_rendered_without_frontier_tokens() -> None:
    frontier = RecordingFrontier()

    result = run_query(
        _context(TypedExactRepository(), frontier),
        session_id=None,
        query="Where does Atul Singh work?",
    )

    assert result.answer == "Atul Singh works at 63moons."
    assert result.retrieval_metadata.answer_mode == "deterministic-canonical"
    assert result.retrieval_metadata.total_context_tokens == 0
    assert frontier.calls == []


def test_assistant_manager_is_not_collapsed_into_manager() -> None:
    plan = AdaptivePlanner().plan("Who is Atul Singh's assistant manager?")

    assert plan.predicate_hint == "HAS_ASSISTANT_MANAGER"


def test_school_query_routes_to_exact_canonical_claims() -> None:
    plan = AdaptivePlanner().plan("What school did Atul Singh attend?")

    assert plan.primary_route is RetrievalRoute.L1
    assert plan.predicate_hint == "ATTENDS_SCHOOL"


def test_version_query_uses_verified_postgres_neighbor_context() -> None:
    frontier = RecordingFrontier()
    context = _context(TypedNeighborRepository(), frontier)
    context.core = None

    result = run_query(
        context,
        session_id=None,
        query="What changed in v0.1.0?",
    )

    assert result.answerability_state == AnswerabilityState.ANSWERABLE.value
    assert result.retrieval_metadata.routes_attempted == ["L2"]
    assert "validation fixes and improved checks" in frontier.calls[0]


def test_worked_with_is_relationship_discovery_not_employer_lookup() -> None:
    plan = AdaptivePlanner().plan("Who worked with Atul Singh on Project Orion?")

    assert plan.primary_route is RetrievalRoute.L2
    assert plan.predicate_hint is None


def test_unrelated_semantic_body_is_not_answerable() -> None:
    plan = RetrievalPlan(
        query="Tell me about Muspar",
        intent="semantic",
        primary_route="L2",
        routes=["L2"],
    )
    unrelated = VerifiedEvidence.model_validate(
        RetrievalCandidate.from_row(
            _canonical_claim(
                predicate=None,
                claim_id=None,
                text="Atul Singh works on Project Orion.",
            ),
            canonical=True,
        ).model_dump()
    )

    assessment = EvidenceGate().assess(
        plan,
        [unrelated],
        attempted_routes=[RetrievalRoute.L2],
    )

    assert assessment.state is AnswerabilityState.INSUFFICIENT_EVIDENCE
    assert assessment.verified_evidence == []


def test_keyword_inside_a_longer_word_sets_no_expected_label() -> None:
    # "work" inside "workshop" is not a question about an employer.
    plan = AdaptivePlanner().plan("When did Melanie go to the pottery workshop?")

    assert plan.predicate_hint is None


def _expected_label_plan(query: str) -> RetrievalPlan:
    return RetrievalPlan(
        query=query,
        intent="current_fact",
        primary_route="L1",
        routes=["L1", "L2", "L4"],
        predicate_hint="PREFERS",
        requires_conflict_check=True,
    )


def _verified(**overrides: Any) -> VerifiedEvidence:
    return VerifiedEvidence.model_validate(
        RetrievalCandidate.from_row(_canonical_claim(**overrides), canonical=True).model_dump()
    )


_ALL_ROUTES = [RetrievalRoute.L1, RetrievalRoute.L2, RetrievalRoute.L4]


def test_missing_expected_label_still_escalates_while_routes_remain() -> None:
    found = _verified(predicate="HAS_FAVORITE_COLOR", object_value="chartreuse",
                      text="Zorblax's favourite colour is chartreuse.")

    assessment = EvidenceGate().assess(
        _expected_label_plan("What is Zorblax's favourite colour?"),
        [found],
        attempted_routes=[RetrievalRoute.L1],
    )

    assert assessment.state is AnswerabilityState.INSUFFICIENT_EVIDENCE
    assert assessment.can_escalate


def test_found_memory_is_kept_when_no_fact_has_the_expected_label() -> None:
    # After the last route, a memory that matches the question must reach the
    # answer model instead of being discarded only because its label differs.
    found = _verified(predicate="HAS_FAVORITE_COLOR", object_value="chartreuse",
                      text="Zorblax's favourite colour is chartreuse.")

    assessment = EvidenceGate().assess(
        _expected_label_plan("What is Zorblax's favourite colour?"),
        [found],
        attempted_routes=_ALL_ROUTES,
    )

    assert assessment.state is AnswerabilityState.ANSWERABLE
    assert [row.object_value for row in assessment.verified_evidence] == ["chartreuse"]


def test_fallback_memories_are_not_checked_for_label_conflicts() -> None:
    # With no fact for the asked label, two values of another label are just
    # found memories (Melanie plays two instruments), not a contradiction.
    rows = [
        _verified(claim_id="c1", subject_id="entity-melanie", predicate="PLAYS",
                  object_value="clarinet", text="Melanie plays the clarinet."),
        _verified(claim_id="c2", subject_id="entity-melanie", predicate="PLAYS",
                  object_value="violin", text="Melanie plays the violin."),
    ]

    assessment = EvidenceGate().assess(
        _expected_label_plan("Which instruments are Melanie's favourite to play?"),
        rows,
        attempted_routes=_ALL_ROUTES,
    )

    assert assessment.state is AnswerabilityState.ANSWERABLE
    assert len(assessment.verified_evidence) == 2


def test_exact_label_facts_still_win_over_other_memories() -> None:
    exact = _verified(claim_id="c1", predicate="PREFERS", object_value="chartreuse",
                      text="Zorblax prefers chartreuse.")
    other = _verified(claim_id="c2", predicate="HAS_FAVORITE_FOOD", object_value="soup",
                      text="Zorblax's favourite food is soup.")

    assessment = EvidenceGate().assess(
        _expected_label_plan("What is Zorblax's favourite colour?"),
        [exact, other],
        attempted_routes=_ALL_ROUTES,
    )

    assert assessment.state is AnswerabilityState.ANSWERABLE
    assert [row.object_value for row in assessment.verified_evidence] == ["chartreuse"]


def test_conflicting_active_values_are_not_answerable() -> None:
    plan = RetrievalPlan(
        query="What is the current role?",
        intent="current_fact",
        primary_route="L1",
        routes=["L1"],
        predicate_hint="has_role",
        requires_conflict_check=True,
    )
    rows = [
        RetrievalCandidate.from_row(
            _canonical_claim(claim_id="c1", object_value="Director"), canonical=True
        ),
        RetrievalCandidate.from_row(
            _canonical_claim(claim_id="c2", object_value="Engineer"), canonical=True
        ),
    ]
    evidence = CanonicalVerifier().verify(rows, plan=plan, tenant_id="_default")
    assessment = EvidenceGate().assess(plan, evidence, attempted_routes=[RetrievalRoute.L1])
    assert assessment.state is AnswerabilityState.CONFLICTING_EVIDENCE
    assert not assessment.can_escalate


def _current_fact_plan(query: str, predicate_hint: str | None = None) -> RetrievalPlan:
    return RetrievalPlan(
        query=query,
        intent="current_fact",
        primary_route="L1",
        routes=["L1"],
        predicate_hint=predicate_hint,
        requires_conflict_check=True,
    )


def test_two_values_of_a_many_valued_label_are_not_a_conflict() -> None:
    # The registry gives PREFERS many values at once: Caroline prefers both.
    rows = [
        _verified(claim_id="c1", subject_id="entity-caroline", predicate="PREFERS",
                  object_value="painting", text="Caroline prefers painting."),
        _verified(claim_id="c2", subject_id="entity-caroline", predicate="PREFERS",
                  object_value="hiking", text="Caroline prefers hiking."),
    ]

    assessment = EvidenceGate().assess(
        _current_fact_plan("What does Caroline prefer?", predicate_hint="PREFERS"),
        rows,
        attempted_routes=[RetrievalRoute.L1],
    )

    assert assessment.state is AnswerabilityState.ANSWERABLE
    assert assessment.conflicts == []


def test_two_values_of_an_unregistered_label_are_not_a_conflict() -> None:
    # Labels outside the registry (ENJOYS) default to many values.
    rows = [
        _verified(claim_id="c1", subject_id="entity-caroline", predicate="ENJOYS",
                  object_value="painting", text="Caroline enjoys painting."),
        _verified(claim_id="c2", subject_id="entity-caroline", predicate="ENJOYS",
                  object_value="hiking", text="Caroline enjoys hiking."),
    ]

    assessment = EvidenceGate().assess(
        _current_fact_plan("What does Caroline enjoy?"),
        rows,
        attempted_routes=[RetrievalRoute.L1],
    )

    assert assessment.state is AnswerabilityState.ANSWERABLE
    assert len(assessment.verified_evidence) == 2


def test_a_clash_in_a_label_the_question_does_not_ask_about_does_not_block_it() -> None:
    # Two cities for Calvin (a one-value label) say nothing about his goal.
    rows = [
        _verified(claim_id="c1", subject_id="entity-calvin", predicate="LOCATED_IN",
                  object_value="Boston", text="Calvin lives in Boston."),
        _verified(claim_id="c2", subject_id="entity-calvin", predicate="LOCATED_IN",
                  object_value="Tokyo", text="Calvin lives in Tokyo."),
        _verified(claim_id="c3", subject_id="entity-calvin", predicate="HAS_GOAL",
                  object_value="expand his brand worldwide",
                  text="Calvin's biggest goal is to expand his brand worldwide."),
    ]

    assessment = EvidenceGate().assess(
        _current_fact_plan("What is Calvin's biggest current goal?"),
        rows,
        attempted_routes=[RetrievalRoute.L1],
    )

    assert assessment.state is AnswerabilityState.ANSWERABLE
    assert len(assessment.verified_evidence) == 3


def test_a_conflict_flagged_in_storage_still_blocks_the_answer() -> None:
    flagged = _verified(claim_id="c1", subject_id="entity-calvin", predicate="ENJOYS",
                        object_value="painting", text="Calvin enjoys painting.", conflict=True)

    assessment = EvidenceGate().assess(
        _current_fact_plan("What does Calvin enjoy?"),
        [flagged],
        attempted_routes=[RetrievalRoute.L1],
    )

    assert assessment.state is AnswerabilityState.CONFLICTING_EVIDENCE
    assert assessment.conflicts == ["c1"]


def test_a_keyword_in_a_question_asking_for_more_is_only_a_label_guess() -> None:
    plan = AdaptivePlanner().plan("How does John say his team handles tough opponents?")

    assert plan.predicate_hint == "MEMBER_OF"
    assert plan.predicate_hint_guessed
    assert not plan.requires_conflict_check


def test_a_question_asking_only_for_the_label_keeps_the_exact_lookup() -> None:
    for query in (
        "Who is Atul Singh's manager?",
        "Where does Dave live?",
        "Which team is John on?",
        "What is Angie's current role?",
    ):
        plan = AdaptivePlanner().plan(query)

        assert plan.primary_route is RetrievalRoute.L1, query
        assert not plan.predicate_hint_guessed, query
        assert plan.requires_conflict_check, query


def test_a_yes_no_question_is_not_answered_by_a_label_value() -> None:
    plan = AdaptivePlanner().plan("Does James live in Connecticut?")

    assert plan.predicate_hint == "LOCATED_IN"
    assert plan.predicate_hint_guessed


def _guessed_label_plan(query: str) -> RetrievalPlan:
    return RetrievalPlan(
        query=query,
        intent="current_fact",
        primary_route="L1",
        routes=["L1", "L2", "L4"],
        predicate_hint="MEMBER_OF",
        predicate_hint_guessed=True,
    )


def test_a_guessed_label_fact_does_not_end_the_search_before_discovery() -> None:
    label_fact = _verified(claim_id="c1", subject_id="entity-john", predicate="MEMBER_OF",
                           object_value="hiking club", text="John is a member of a hiking club.")

    assessment = EvidenceGate().assess(
        _guessed_label_plan("How does John say his team handles tough opponents?"),
        [label_fact],
        attempted_routes=[RetrievalRoute.L1],
    )

    assert assessment.state is AnswerabilityState.PARTIALLY_ANSWERABLE
    assert assessment.can_escalate
    assert assessment.next_route is RetrievalRoute.L2


def test_found_memories_join_guessed_label_facts_after_discovery() -> None:
    label_fact = _verified(claim_id="c1", subject_id="entity-john", predicate="MEMBER_OF",
                           object_value="hiking club", text="John is a member of a hiking club.")
    memory = _verified(claim_id=None, predicate=None,
                       text="John said his team handles tough opponents by backing each other up.")
    unrelated = _verified(claim_id=None, predicate=None, text="Maria baked bread on Sunday.")

    assessment = EvidenceGate().assess(
        _guessed_label_plan("How does John say his team handles tough opponents?"),
        [memory, unrelated, label_fact],
        attempted_routes=[RetrievalRoute.L1, RetrievalRoute.L2],
    )

    assert assessment.state is AnswerabilityState.ANSWERABLE
    assert [row.content for row in assessment.verified_evidence] == [
        "John is a member of a hiking club.",
        "John said his team handles tough opponents by backing each other up.",
    ]


class GuessedLabelRepository:
    """L1 holds John's team label; only memory discovery finds the answer."""

    def __init__(self) -> None:
        self.calls: list[RetrievalRoute] = []

    def retrieve(self, *, route: RetrievalRoute, **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        self.calls.append(route)
        if route is RetrievalRoute.L1:
            return [
                _canonical_claim(memory_id="memory-john", claim_id="claim-team",
                                 subject_id="entity-john", subject_name="John",
                                 predicate="MEMBER_OF", object_value="hiking club",
                                 text="John is a member of a hiking club.")
            ]
        return []

    def hydrate(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return [
            _canonical_claim(memory_id="memory-episode", claim_id=None, predicate=None,
                             text="John said his team handles tough opponents by "
                                  "backing each other up.")
        ]


class EpisodeDiscovery:
    def vector_search(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"memory_id": "memory-episode", "score": 0.9}]


def test_a_guessed_label_is_answered_by_the_model_after_memory_discovery() -> None:
    frontier = RecordingFrontier()

    result = run_query(
        _context(GuessedLabelRepository(), frontier, neo=EpisodeDiscovery()),
        session_id=None,
        query="How does John say his team handles tough opponents?",
    )

    assert result.retrieval_metadata.routes_attempted == ["L1", "L2"]
    assert result.retrieval_metadata.answer_mode != "deterministic-canonical"
    assert result.answer == "verified answer"
    assert "hiking club" in frontier.calls[0]
    assert "backing each other up" in frontier.calls[0]


class EmptyFirstFrontier(RecordingFrontier):
    """Leaves the answer empty (NEED_MORE) for the first N calls, then answers."""

    def __init__(self, empty_replies: int) -> None:
        super().__init__()
        self.empty_replies = empty_replies

    def answer(
        self,
        *,
        system_prompt: str,
        msc: str,
        user_query: str,
        allow_need_more: bool = True,
    ) -> FrontierVerdict:
        del system_prompt, user_query, allow_need_more
        self.calls.append(msc)
        if len(self.calls) <= self.empty_replies:
            return FrontierVerdict(verdict="NEED_MORE", answer="", reason="missing fact")
        return FrontierVerdict(verdict="ANSWER", answer="verified answer")


def test_final_answer_asks_again_when_the_model_leaves_it_empty() -> None:
    frontier = EmptyFirstFrontier(empty_replies=1)
    result = run_query(_context(RecentRepository(), frontier, neo=NeoDiscovery()),
                       session_id=None, query="What happened recently?")

    assert result.answer == "verified answer"
    assert len(frontier.calls) == 2


def test_short_answer_says_no_information_when_the_model_never_answers() -> None:
    frontier = EmptyFirstFrontier(empty_replies=5)
    result = run_query(_context(RecentRepository(), frontier, neo=NeoDiscovery()),
                       session_id=None, query="What happened recently?", answer_style="short")

    assert result.answer == "No information available."
    assert len(frontier.calls) == 2  # asked once more, not endlessly


CAROLINE, MELANIE, GROUP = (UUID(int=n) for n in (1, 2, 3))


class NamedFactsRepository:
    """Two people with one fact each; search by meaning only finds Melanie."""

    facts = {
        UUID(int=11): (CAROLINE, "NECKLACE_SYMBOLIZES", None, "love, faith and strength"),
        UUID(int=12): (MELANIE, "JOINED", GROUP, None),
    }

    def __init__(self) -> None:
        self.searches: list[str] = []

    def _claim(self, claim_id: UUID) -> MemoryClaim:
        subject, predicate, entity, value = self.facts[claim_id]
        now = datetime(2023, 5, 8, tzinfo=timezone.utc)
        return MemoryClaim(
            claim_id, "_default", subject, predicate, entity, value,
            "ENTITY" if entity else "STRING", "ACTIVE", 0.9, None, None, now, None, None, None,
            None, None, None, {}, now, now,
        )

    def get_current_state(self, *, memory_id: UUID, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            node=SimpleNamespace(id=memory_id, revision=1, status="ACTIVE"),
            current_version=None,
            claims=[self._claim(key) for key, fact in self.facts.items() if fact[0] == memory_id],
        )

    def get_evidence(self, **_kwargs: Any) -> list[Any]:
        return []

    def get_canonical_names(self, memory_ids: list[UUID], **_kwargs: Any) -> dict[UUID, str]:
        names = {CAROLINE: "Caroline", MELANIE: "Melanie", GROUP: "pottery class"}
        return {key: names[key] for key in memory_ids}

    def keyword_search(self, query: str, **_kwargs: Any) -> list[dict[str, Any]]:
        self.searches.append(query)
        return [{"memory_id": CAROLINE, "claim_id": UUID(int=11), "score": 3.0}]


class MelanieDiscovery:
    def vector_search(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"memory_id": str(MELANIE), "tenant_id": "_default", "score": 0.8}]


def _ask_named(query: str, **settings: bool) -> tuple[NamedFactsRepository, PromptFrontier, Any]:
    repository, frontier = NamedFactsRepository(), PromptFrontier()
    context = _context(repository, frontier, neo=MelanieDiscovery())
    for name, value in settings.items():
        setattr(context.cfg.retrieval, name, value)
    result = run_query(context, session_id=None, query=query, answer_style="short")
    return repository, frontier, result


def test_found_facts_show_names_instead_of_ids() -> None:
    query = "What has Melanie joined?"
    _, _, before = _ask_named(query)
    _, _, after = _ask_named(query, fact_names=True)

    assert [row.subject_name for row in before.verified_evidence] == [None]
    fact = after.verified_evidence[0]
    assert (fact.subject_name, fact.object_entity_name) == ("Melanie", "pottery class")


def test_a_fact_is_kept_when_only_the_name_of_its_object_matches() -> None:
    query = "Who enjoys pottery?"
    _, _, before = _ask_named(query)
    _, _, after = _ask_named(query, fact_names=True)

    assert before.verified_evidence == []
    assert [row.object_entity_name for row in after.verified_evidence] == ["pottery class"]


def test_keyword_search_adds_a_fact_that_vector_search_missed() -> None:
    query = "What does the necklace symbolize?"
    repository, _, before = _ask_named(query)
    assert repository.searches == [] and before.verified_evidence == []

    repository, _, after = _ask_named(query, keyword_search=True, fact_names=True)
    assert repository.searches == [query]
    fact = after.verified_evidence[0]
    assert (fact.subject_name, fact.object_value) == ("Caroline", "love, faith and strength")
    assert after.retrieval_metadata.candidates_discovered == 2


def test_a_failing_keyword_search_leaves_the_vector_results() -> None:
    class Broken(NamedFactsRepository):
        def keyword_search(self, query: str, **_kwargs: Any) -> list[dict[str, Any]]:
            raise ConnectionError("full-text search failed")

    context = _context(Broken(), PromptFrontier(), neo=MelanieDiscovery())
    context.cfg.retrieval.keyword_search = True
    result = run_query(context, session_id=None, query="What has Melanie joined?")
    assert [row.predicate for row in result.verified_evidence] == ["JOINED"]


def test_merged_ranking_keeps_the_top_of_both_lists() -> None:
    def row(name: str, meaning: float | None, words: float | None) -> VerifiedEvidence:
        return VerifiedEvidence(memory_id=name, text=name, retrieval_score=meaning,
                                keyword_score=words)

    plan = RetrievalPlan(query="x", max_candidates=3, intent="semantic", primary_route="L2")
    rows = [row("m1", 0.9, None), row("m2", 0.8, None), row("both", 0.7, 2.0),
            row("w1", None, 3.0), row("w3", None, 1.0)]

    kept = [item.memory_id for item in _rank_and_limit_semantic_evidence(rows, plan)]
    assert kept[0] == "both" and set(kept[1:]) == {"m1", "w1"}
    # Without keyword results the order by meaning is untouched.
    only_vectors = _rank_and_limit_semantic_evidence(rows[:2], plan)
    assert [item.memory_id for item in only_vectors] == ["m1", "m2"]


class MessagesRepository(NamedFactsRepository):
    """NamedFactsRepository plus the ledger of original messages."""

    messages = (
        ("evt-1", "Caroline: My necklace stands for love, faith and strength."),
        ("evt-2", "Melanie: I joined an aerial yoga class."),
        ("evt-3", "Melanie: The weather was lovely."),
    )

    def list_messages(self, *, tenant_id: str) -> list[dict[str, Any]]:
        assert tenant_id == "_default"
        return [
            {"event_id": key, "payload": {"turn_pair": {
                "user": {"content": text, "timestamp": "2023-05-08T13:56:00"},
                "assistant": {"content": ""},
            }}}
            for key, text in self.messages
        ]


class WordEmbedding(DeterministicEmbeddingService):
    """One dimension per known word, so closeness is easy to follow."""

    words = ("yoga", "melanie", "necklace", "weather")

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def embed(self, text: str) -> list[float]:
        return [float(word in text.lower()) for word in self.words] + [0.01]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(texts)
        return [self.embed(text) for text in texts]


def _ask_with_messages(
    repository: Any, *, embed: Any = None, budget: int = 2100, on: bool = True
) -> tuple[str, Any]:
    _messages._cache = _messages._VectorCache()
    frontier = RecordingFrontier()
    context = _context(repository, frontier, neo=MelanieDiscovery())
    context.embed = embed or WordEmbedding()
    context.cfg.retrieval.message_search = on
    context.cfg.retrieval.message_budget_tokens = budget
    result = run_query(context, session_id=None, query="Which yoga class has Melanie joined?")
    return frontier.calls[0], result


def test_message_search_shows_the_closest_original_messages_next_to_the_facts() -> None:
    without, before = _ask_with_messages(MessagesRepository(), on=False)
    shown, after = _ask_with_messages(MessagesRepository())

    assert "aerial yoga" not in without and "###" not in without
    assert before.retrieval_metadata.messages_shown == 0
    facts, messages = shown.split("### Original messages")
    assert "predicate: JOINED" in facts
    assert "user: [2023-05-08T13:56:00] Melanie: I joined an aerial yoga class." in messages
    order = [messages.index(word) for word in ("aerial yoga", "weather", "necklace")]
    assert order == sorted(order)  # closest to the question first
    assert after.retrieval_metadata.messages_shown == 3


def test_messages_take_their_room_from_the_facts_and_stay_within_it() -> None:
    shown, result = _ask_with_messages(MessagesRepository(), budget=45)
    assert "aerial yoga" in shown and "necklace" not in shown
    assert result.retrieval_metadata.messages_shown in (1, 2)

    plan = RetrievalPlan(query="word", primary_route=RetrievalRoute.L2)
    rows = [
        VerifiedEvidence(memory_id=str(n), tenant_id="_default", body="word " * 100)
        for n in range(20)
    ]
    assessment = EvidenceGate().assess(plan, rows, attempted_routes=[RetrievalRoute.L2])
    builder = ContextBuilder(context_window=2000, evidence_share=0.7)
    alone = builder.build(plan, assessment)
    shared = builder.build(plan, assessment, messages=["hello " * 600])
    assert shared.count("memory_id=") < alone.count("memory_id=")
    assert abs(count_tokens(shared) - count_tokens(alone)) < 60


def test_a_very_long_message_is_cut_to_the_budget() -> None:
    class LongMessage(MessagesRepository):
        messages = (("evt-1", "Melanie: yoga " + "blah " * 5000),)

    shown, result = _ask_with_messages(LongMessage(), budget=100)
    assert result.retrieval_metadata.messages_shown == 1
    assert "Melanie: yoga" in shown and shown.count("blah") <= 100


def test_message_vectors_are_computed_once() -> None:
    repository, embed = MessagesRepository(), WordEmbedding()
    _ask_with_messages(repository, embed=embed)
    found = _messages.find_messages(repository, embed, "yoga", tenant_id="_default", budget=100)
    assert "aerial yoga" in found[0]
    assert [len(batch) for batch in embed.batches] == [3]


def test_a_failing_message_search_leaves_the_facts() -> None:
    shown, result = _ask_with_messages(NamedFactsRepository())  # has no ledger access
    assert "predicate: JOINED" in shown and "###" not in shown
    assert result.retrieval_metadata.messages_shown == 0


def test_the_person_rule_is_only_sent_when_switched_on() -> None:
    query = "What has Melanie joined?"
    _, off, _ = _ask_named(query, fact_names=True)
    _, on, _ = _ask_named(query, fact_names=True, check_person=True)

    assert "not evidence about another person" not in off.prompts[0][0]
    assert on.prompts[0][0].startswith("Check whom each fact is about")
    # A principle, not a hint to pick the "not mentioned" option.
    assert "not mentioned" not in on.prompts[0][0].casefold()
