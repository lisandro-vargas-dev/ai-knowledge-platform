"""Unit tests for Selective Hybrid QueryPlannerService (0 ms heuristic + bounded LLM)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.services.query_planner_service import QueryPlan, QueryPlannerService


def _make_llm_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class TestQueryPlannerHeuristic:
    """Tests for deterministic 0 ms heuristic planning."""

    def test_factual_single_intent_uses_heuristic_zero_llm(self) -> None:
        mock_llm = AsyncMock()
        planner = QueryPlannerService(
            settings=Settings(openai_api_key="sk-real-test-key", rag_llm_planner_mode="auto"),
            llm_client=mock_llm,
            allow_llm_in_tests=True,
        )

        plan = asyncio.run(
            planner.plan("What is the orbital velocity of Mars?")
        )

        assert isinstance(plan, QueryPlan)
        assert plan.query_type == "factual"
        assert plan.planner_mode == "heuristic"
        assert plan.include_ficha is False
        assert plan.sub_queries == ["What is the orbital velocity of Mars?"]
        assert plan.planning_ms >= 0.0
        mock_llm.create_chat_completion.assert_not_awaited()

    def test_metadata_and_structure_queries_trigger_include_ficha(self) -> None:
        planner = QueryPlannerService(settings=Settings(openai_api_key="mock-key"))

        author_plan = planner.plan_heuristic("¿Quién es el autor del documento?")
        assert author_plan.query_type == "metadata_or_structure"
        assert author_plan.include_ficha is True
        assert author_plan.planner_mode == "heuristic"

        chapters_plan = planner.plan_heuristic("What chapters are included in this book?")
        assert chapters_plan.query_type == "metadata_or_structure"
        assert chapters_plan.include_ficha is True

    def test_global_summary_and_compare_queries_trigger_include_ficha_and_split(self) -> None:
        planner = QueryPlannerService(settings=Settings(openai_api_key="mock-key"))

        summary_plan = planner.plan_heuristic("Resume los temas principales del libro")
        assert summary_plan.query_type == "global_summary_or_compare"
        assert summary_plan.include_ficha is True

        cmp_plan = planner.plan_heuristic("Compare Chapter 1 and Chapter 3 on governance")
        assert cmp_plan.query_type == "global_summary_or_compare"
        assert cmp_plan.include_ficha is True
        assert len(cmp_plan.sub_queries) == 3
        assert "Chapter 1 governance" in cmp_plan.sub_queries
        assert "Chapter 3 governance" in cmp_plan.sub_queries

    def test_composite_multi_part_splits_into_focused_sub_queries(self) -> None:
        planner = QueryPlannerService(settings=Settings(openai_api_key="mock-key"))

        plan = planner.plan_heuristic(
            "¿Qué hizo Roberto López en la fábrica? ¿Cuál fue el resultado de su auditoría?"
        )

        assert plan.query_type == "composite_multi_part"
        assert 2 <= len(plan.sub_queries) <= 4
        assert any("Roberto López" in q for q in plan.sub_queries)
        assert any("auditoría" in q for q in plan.sub_queries)
        assert "Roberto López" in plan.detected_entities

    def test_conversational_followup_resolves_entities_from_history(self) -> None:
        planner = QueryPlannerService(settings=Settings(openai_api_key="mock-key"))
        history = [
            {"role": "user", "content": "¿Qué cargo tuvo Roberto López en la Fábrica Nacional?"},
            {"role": "assistant", "content": "Roberto López fue Director Técnico en 2021."},
        ]

        plan = planner.plan_heuristic("¿Y qué propuso él después?", history=history)

        assert plan.query_type == "conversational_followup"
        assert "Roberto López" in plan.rewritten_query
        assert len(plan.sub_queries) >= 1
        assert any("Roberto López" in sq for sq in plan.sub_queries)


class TestQueryPlannerSelectiveLLM:
    """Tests for bounded selective LLM planner & deterministic fallbacks."""

    def test_complex_query_invokes_llm_planner_and_parses_json(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.create_chat_completion.return_value = _make_llm_response(
            """```json
{
  "query_type": "composite_multi_part",
  "rewritten_query": "Compare Roberto López role and 2024 budget reforms",
  "sub_queries": [
    "Roberto López role in Fábrica Nacional",
    "2024 budget reforms outcomes"
  ],
  "include_ficha": false
}
```"""
        )
        planner = QueryPlannerService(
            settings=Settings(
                openai_api_key="sk-real-test-key",
                rag_llm_planner_mode="auto",
                rag_planner_timeout_seconds=1.5,
            ),
            llm_client=mock_llm,
            allow_llm_in_tests=True,
        )

        # Composite question mentioning author guarantees heuristic include_ficha stays preserved
        plan = asyncio.run(
            planner.plan("¿Quién es el autor y cuáles fueron las reformas presupuestarias de 2024?")
        )

        mock_llm.create_chat_completion.assert_awaited_once()
        assert plan.planner_mode == "llm"
        assert plan.query_type == "composite_multi_part"
        assert plan.sub_queries == [
            "Roberto López role in Fábrica Nacional",
            "2024 budget reforms outcomes",
        ]
        # OR-preserved so heuristic metadata need cannot be dropped by LLM
        assert plan.include_ficha is True

    def test_llm_timeout_falls_back_cleanly_to_heuristic(self) -> None:
        async def _slow_completion(**_kwargs: object) -> SimpleNamespace:
            await asyncio.sleep(0.65)
            return _make_llm_response("{}")

        mock_llm = AsyncMock()
        mock_llm.create_chat_completion.side_effect = _slow_completion

        planner = QueryPlannerService(
            settings=Settings(
                openai_api_key="sk-real-test-key",
                rag_llm_planner_mode="always",
                rag_planner_timeout_seconds=0.5,
            ),
            llm_client=mock_llm,
            allow_llm_in_tests=True,
        )

        plan = asyncio.run(planner.plan("¿Qué capítulos tiene el libro?"))
        assert plan.planner_mode == "heuristic"
        assert plan.include_ficha is True
        assert plan.planning_ms >= 400.0

    def test_llm_error_or_invalid_json_falls_back_to_heuristic(self) -> None:
        mock_llm = AsyncMock()
        mock_llm.create_chat_completion.return_value = _make_llm_response("not valid json at all")

        planner = QueryPlannerService(
            settings=Settings(
                openai_api_key="sk-real-test-key",
                rag_llm_planner_mode="always",
            ),
            llm_client=mock_llm,
            allow_llm_in_tests=True,
        )

        plan = asyncio.run(planner.plan("Summarize the project roadmap"))
        assert plan.planner_mode == "heuristic"
        assert plan.query_type == "global_summary_or_compare"
        assert plan.include_ficha is True

    def test_planner_mode_off_and_mock_key_never_call_llm(self) -> None:
        mock_llm = AsyncMock()

        off_planner = QueryPlannerService(
            settings=Settings(openai_api_key="sk-real-test-key", rag_llm_planner_mode="off"),
            llm_client=mock_llm,
            allow_llm_in_tests=True,
        )
        plan_off = asyncio.run(off_planner.plan("Compare alpha and beta approaches"))
        assert plan_off.planner_mode == "heuristic"

        mock_planner = QueryPlannerService(
            settings=Settings(openai_api_key="mock-key", rag_llm_planner_mode="always"),
            llm_client=mock_llm,
            allow_llm_in_tests=True,
        )
        plan_mock = asyncio.run(mock_planner.plan("Compare alpha and beta approaches"))
        assert plan_mock.planner_mode == "heuristic"
        mock_llm.create_chat_completion.assert_not_awaited()
