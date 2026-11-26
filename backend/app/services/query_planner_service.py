"""Selective Hybrid Query Planner for OP RAG retrieval.

Performs fast (0 ms) deterministic query classification, coreference resolution,
and multi-part decomposition, invoking a bounded-timeout LLM planner only for
complex composite, global/comparative, or multi-turn follow-up queries when a
live LLM client is available.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

from app.config import Settings, get_settings, is_mock_api_key
from app.services.lexical_search_service import fold_accents

logger = logging.getLogger(__name__)

QueryType = Literal[
    "factual",
    "composite_multi_part",
    "metadata_or_structure",
    "global_summary_or_compare",
    "conversational_followup",
]

_PLANNER_PROMPT = """\
You are a query planning module for a Retrieval-Augmented Generation (RAG) system.
Given the user's latest question and optional recent conversation history, output a strict JSON object with:
{{
  "query_type": "factual" | "composite_multi_part" | "metadata_or_structure" | "global_summary_or_compare" | "conversational_followup",
  "rewritten_query": "Self-contained standalone query resolving any pronouns or references from history",
  "sub_queries": ["1 to 4 concise, orthogonal search queries in the document's language"],
  "include_ficha": true or false
}}

Set "include_ficha": true whenever the question asks about author, role, title, book/document overview, chapters, table of contents, prologue, organizations, or compares/summarizes entire documents.
Respond ONLY with valid JSON."""

_METADATA_STRUCTURE_RE = re.compile(
    r"\b(?:"
    r"autor(?:es)?|author(?:s)?|escritor(?:a)?|writer|written\s+by|escrito\s+por|"
    r"quien\s+escribio|who\s+wrote|cargo|puesto|"
    r"titulo|title|editorial|publisher|edicion|edition|publicado|published|"
    r"indice|tabla\s+de\s+contenidos?|table\s+of\s+contents|"
    r"cuant[oa]s\s+(?:partes|capitulos|secciones)|how\s+many\s+(?:parts|chapters|sections)|"
    r"que\s+capitulos|what\s+chapters|estructura\s+del\s+(?:libro|documento)|"
    r"book\s+structure|document\s+structure|ficha\s+del\s+documento|document\s+sheet"
    r")\b",
    re.IGNORECASE,
)

_GLOBAL_SUMMARY_COMPARE_RE = re.compile(
    r"\b(?:"
    r"resumen|resumir|resume|summarize|summary|de\s+que\s+trata|"
    r"what\s+is\s+(?:this|the)\s+(?:book|document)\s+about|overview|vision\s+general|"
    r"temas\s+principales|main\s+themes|"
    r"compara(?:r)?|compare|comparison|comparacion|diferencias?\s+entre|differences?\s+between|"
    r"versus|vs\.?|ambos\s+documentos|both\s+documents"
    r")\b",
    re.IGNORECASE,
)

_FICHA_SECTION_HINT_RE = re.compile(
    r"\b(?:prologo|prologue|epilogo|epilogue|prefacio|preface|libro|book)\b",
    re.IGNORECASE,
)

# Check raw accented text for Spanish pronouns so article 'el' does not false-trigger
_RAW_ES_PRONOUN_RE = re.compile(
    r"\b(?:él|ella|ellos|ellas|éste|ésta|éstos|éstas|ése|ésa|ésos|ésas|aquél|aquélla)\b",
    re.IGNORECASE,
)

_FOLDED_FOLLOWUP_RE = re.compile(
    r"\b(?:"
    r"he|she|they|him|her|them|his|their|its|"
    r"eso|esto|ese|esa|esos|esas|aquel|aquella|dicho|dicha|mencionad[oa]|"
    r"and\s+what|what\s+about|why\s+did|how\s+did|explain\s+more|"
    r"y\s+que|que\s+hay\s+de|por\s+que|como\s+lo|explica\s+mas|"
    r"that\s+model|that\s+approach|this\s+approach|this\s+model"
    r")\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\?\s*(?=\S)|;\s*|,\s+(?:y|and)\s+|\s+(?:y\s+que|and\s+what|y\s+como|and\s+how|y\s+cual|and\s+which|ademas|also)\s+)",
    re.IGNORECASE,
)

_STOP_PROPER_NOUNS = frozenset(
    {
        "What",
        "Who",
        "Where",
        "When",
        "Why",
        "How",
        "Which",
        "And",
        "The",
        "This",
        "That",
        "These",
        "Those",
        "Compare",
        "Explain",
        "Summarize",
        "Tell",
        "Give",
        "Que",
        "Qué",
        "Quien",
        "Quién",
        "Quienes",
        "Quiénes",
        "Cual",
        "Cuál",
        "Cuales",
        "Cuáles",
        "Como",
        "Cómo",
        "Donde",
        "Dónde",
        "Cuando",
        "Cuándo",
        "Cuanto",
        "Cuántos",
        "Cuántas",
        "El",
        "La",
        "Los",
        "Las",
        "Un",
        "Una",
        "Por",
        "Para",
        "En",
        "De",
        "Del",
        "Sobre",
        "Compara",
        "Explica",
        "Resume",
        "Source",
        "Document",
        "Documento",
        "Based",
    }
)

_ENTITY_RE = re.compile(
    r"\b([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñA-ZÁÉÍÓÚÜÑ0-9\-]*(?:\s+(?:de|del|la|las|los|y|of|the|&)?\s*[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñA-ZÁÉÍÓÚÜÑ0-9\-]*){0,4})\b"
)
_QUOTED_RE = re.compile(r'["“«]([^"”»]{2,80})["”»]')


@dataclass
class QueryPlan:
    """Structured retrieval plan produced by QueryPlannerService."""

    original_question: str
    rewritten_query: str
    query_type: QueryType
    sub_queries: list[str]
    include_ficha: bool = False
    detected_entities: list[str] = field(default_factory=list)
    planner_mode: Literal["heuristic", "llm"] = "heuristic"
    planning_ms: float = 0.0

    @property
    def standalone_query(self) -> str:
        """Backward-compatible alias for rewritten_query."""
        return self.rewritten_query


def _dedupe_preserve_order(items: Sequence[str], *, limit: int = 4) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        clean = re.sub(r"\s+", " ", item).strip()
        if not clean:
            continue
        key = fold_accents(clean).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(clean)
        if len(result) >= limit:
            break
    return result


class QueryPlannerService:
    """Selective hybrid query planner (0 ms heuristic + bounded optional LLM)."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm_client: Any = None,
        *,
        allow_llm_in_tests: bool = False,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_client = llm_client
        self._allow_llm_in_tests = allow_llm_in_tests

    @staticmethod
    def extract_entities(
        question: str,
        history: Sequence[dict[str, str]] | None = None,
    ) -> list[str]:
        """Extract salient entities and quoted phrases from question and recent history."""
        texts: list[str] = [question]
        if history:
            for turn in reversed(history[-4:]):
                content = turn.get("content", "")
                if content:
                    texts.append(content)

        found: list[str] = []
        for text in texts:
            for quoted in _QUOTED_RE.findall(text):
                found.append(quoted.strip())
            for match in _ENTITY_RE.findall(text):
                candidate = re.sub(r"\s+", " ", match).strip(" .,:;?¿!¡")
                tokens = candidate.split()
                while tokens and tokens[0] in _STOP_PROPER_NOUNS:
                    tokens.pop(0)
                if not tokens:
                    continue
                cleaned = " ".join(tokens)
                if len(cleaned) >= 2 and cleaned not in _STOP_PROPER_NOUNS:
                    found.append(cleaned)
        return _dedupe_preserve_order(found, limit=8)

    @staticmethod
    def _split_composite_clauses(question: str) -> list[str]:
        """Split a multi-part question into focused retrieval sub-queries."""
        cleaned = question.strip()
        if not cleaned:
            return []

        raw_parts = _CLAUSE_SPLIT_RE.split(cleaned)
        clauses: list[str] = []
        for part in raw_parts:
            frag = part.strip(" \t\n¿¡,;:")
            if not frag:
                continue
            # Keep fragments with at least 2 meaningful characters
            if len(frag.split()) >= 2 or len(frag) >= 8:
                clauses.append(frag)

        if len(clauses) <= 1:
            # Handle comparison phrases: "Compare A and B on X"
            cmp_match = re.search(
                r"\b(?:compara(?:r)?|compare|diferencias?\s+entre|differences?\s+between)\s+(.+?)\s+(?:y|and|vs\.?|versus)\s+(.+?)(?:\s+(?:sobre|en|on|regarding)\s+(.+))?$",
                cleaned,
                re.IGNORECASE,
            )
            if cmp_match:
                subj_a = cmp_match.group(1).strip(" ?.")
                subj_b = cmp_match.group(2).strip(" ?.")
                aspect = (cmp_match.group(3) or "").strip(" ?.")
                q_a = f"{subj_a} {aspect}".strip()
                q_b = f"{subj_b} {aspect}".strip()
                return _dedupe_preserve_order([cleaned, q_a, q_b], limit=4)
            return [cleaned]

        return _dedupe_preserve_order(clauses, limit=4)

    @classmethod
    def _resolve_followup_query(
        cls,
        question: str,
        history: Sequence[dict[str, str]],
        entities: Sequence[str],
    ) -> tuple[str, list[str]]:
        """Heuristically resolve pronouns/ellipsis using recent conversation history."""
        recent_user = ""
        recent_assistant = ""
        for turn in reversed(history[-6:]):
            role = turn.get("role", "")
            content = (turn.get("content") or "").strip()
            if not content:
                continue
            if role == "assistant" and not recent_assistant:
                recent_assistant = content
            elif role == "user" and not recent_user:
                recent_user = content
            if recent_user and recent_assistant:
                break

        # Extract salient topic entities from history (excluding terms already in question)
        q_folded = fold_accents(question).lower()
        history_entities = cls.extract_entities("", history=history[-4:])
        missing_entities = [
            ent
            for ent in history_entities
            if fold_accents(ent).lower() not in q_folded
        ]

        # Extract informative non-stopword context terms from previous user turn
        context_terms: list[str] = []
        if missing_entities:
            context_terms.extend(missing_entities[:3])
        if recent_user:
            for word in re.findall(r"[^\W_]{4,}", recent_user):
                w_fold = fold_accents(word).lower()
                if w_fold not in q_folded and w_fold not in {
                    "what",
                    "which",
                    "where",
                    "when",
                    "about",
                    "quien",
                    "como",
                    "donde",
                    "sobre",
                    "cual",
                    "contra",
                    "menciona",
                }:
                    context_terms.append(word)
                if len(context_terms) >= 5:
                    break

        context_str = " ".join(_dedupe_preserve_order(context_terms, limit=4))
        if context_str:
            rewritten = f"{question.strip()} ({context_str})"
            focused = f"{context_str} {question.strip()}"
            sub_queries = _dedupe_preserve_order([rewritten, focused], limit=3)
        else:
            rewritten = question.strip()
            sub_queries = [rewritten]

        return rewritten, sub_queries

    def plan_heuristic(
        self,
        question: str,
        history: Sequence[dict[str, str]] | None = None,
    ) -> QueryPlan:
        """Build a deterministic QueryPlan in <1 ms with zero external API calls."""
        t_start = time.perf_counter()
        raw_q = question.strip()
        folded_q = fold_accents(raw_q)
        entities = self.extract_entities(raw_q, history=history)

        has_metadata_cue = bool(_METADATA_STRUCTURE_RE.search(folded_q))
        has_global_cue = bool(_GLOBAL_SUMMARY_COMPARE_RE.search(folded_q))
        has_ficha_hint = bool(_FICHA_SECTION_HINT_RE.search(folded_q))
        clauses = self._split_composite_clauses(raw_q)
        is_composite = len(clauses) >= 2 or raw_q.count("?") >= 2 or ";" in raw_q

        has_history = bool(history)
        has_pronoun = bool(
            _RAW_ES_PRONOUN_RE.search(raw_q) or _FOLDED_FOLLOWUP_RE.search(folded_q)
        )
        word_count = len(raw_q.split())
        q_entities = self.extract_entities(raw_q, history=None)
        is_short_ellipsis = (
            has_history
            and word_count <= 6
            and not q_entities
            and not has_metadata_cue
            and not has_global_cue
        )
        is_followup = has_history and (has_pronoun or is_short_ellipsis)

        include_ficha = has_metadata_cue or has_global_cue
        if not include_ficha and is_composite:
            include_ficha = any(
                _METADATA_STRUCTURE_RE.search(fold_accents(c))
                or _GLOBAL_SUMMARY_COMPARE_RE.search(fold_accents(c))
                or _FICHA_SECTION_HINT_RE.search(fold_accents(c))
                for c in clauses
            )
        elif not include_ficha and has_ficha_hint and (
            "de que trata" in folded_q.lower() or "about" in folded_q.lower()
        ):
            include_ficha = True

        rewritten = raw_q
        sub_queries: list[str]
        query_type: QueryType

        if is_followup:
            query_type = "conversational_followup"
            rewritten, sub_queries = self._resolve_followup_query(
                raw_q, history or [], entities
            )
            if include_ficha and len(sub_queries) < 4:
                sub_queries = _dedupe_preserve_order(sub_queries + clauses, limit=4)
        elif is_composite and not (
            has_global_cue and raw_q.count("?") < 2 and ";" not in raw_q
        ):
            query_type = "composite_multi_part"
            sub_queries = clauses
        elif has_global_cue:
            query_type = "global_summary_or_compare"
            sub_queries = clauses if len(clauses) > 1 else [raw_q]
        elif has_metadata_cue:
            query_type = "metadata_or_structure"
            sub_queries = [raw_q]
        else:
            query_type = "factual"
            sub_queries = [raw_q]

        planning_ms = max(0.0, (time.perf_counter() - t_start) * 1000.0)
        return QueryPlan(
            original_question=raw_q,
            rewritten_query=rewritten,
            query_type=query_type,
            sub_queries=sub_queries or [raw_q],
            include_ficha=include_ficha,
            detected_entities=entities,
            planner_mode="heuristic",
            planning_ms=planning_ms,
        )

    def _can_use_llm_planner(self) -> bool:
        mode = getattr(self._settings, "rag_llm_planner_mode", "auto")
        if mode == "off" or self._llm_client is None:
            return False
        if "PYTEST_CURRENT_TEST" in os.environ and not self._allow_llm_in_tests:
            return False
        api_key = getattr(self._settings, "openai_api_key", "")
        if not api_key or is_mock_api_key(api_key):
            return False
        return True

    @staticmethod
    def _parse_llm_plan(
        raw_text: str,
        fallback: QueryPlan,
    ) -> QueryPlan | None:
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                return None
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                return None

        if not isinstance(data, dict):
            return None

        allowed_types = {
            "factual",
            "composite_multi_part",
            "metadata_or_structure",
            "global_summary_or_compare",
            "conversational_followup",
        }
        qtype = str(data.get("query_type", fallback.query_type))
        if qtype not in allowed_types:
            qtype = fallback.query_type

        rewritten = str(data.get("rewritten_query") or fallback.rewritten_query).strip()
        raw_subs = data.get("sub_queries")
        if isinstance(raw_subs, list):
            subs = _dedupe_preserve_order([str(s) for s in raw_subs], limit=4)
        else:
            subs = []
        if not subs:
            subs = [rewritten]

        include_ficha = bool(
            data.get("include_ficha")
            if isinstance(data.get("include_ficha"), bool)
            else fallback.include_ficha
        )
        # Never turn off heuristic ficha requirement on explicit metadata/global queries
        include_ficha = include_ficha or fallback.include_ficha

        return QueryPlan(
            original_question=fallback.original_question,
            rewritten_query=rewritten,
            query_type=qtype,  # type: ignore[arg-type]
            sub_queries=subs,
            include_ficha=include_ficha,
            detected_entities=fallback.detected_entities,
            planner_mode="llm",
            planning_ms=0.0,
        )

    async def plan(
        self,
        question: str,
        history: Sequence[dict[str, str]] | None = None,
    ) -> QueryPlan:
        """Selectively run heuristic planning (0 ms) or bounded LLM planning for complex queries."""
        t_start = time.perf_counter()
        heuristic_plan = self.plan_heuristic(question, history=history)

        planner_mode = getattr(self._settings, "rag_llm_planner_mode", "auto")
        should_invoke_llm = (
            planner_mode == "always"
            or (planner_mode == "auto" and heuristic_plan.query_type != "factual")
        )

        if not should_invoke_llm or not self._can_use_llm_planner():
            return heuristic_plan

        history_lines: list[str] = []
        if history:
            for turn in history[-4:]:
                role = turn.get("role", "user")
                content = (turn.get("content") or "").strip()[:300]
                if content:
                    history_lines.append(f"{role}: {content}")
        history_block = "\n".join(history_lines) if history_lines else "(none)"

        messages = [
            {"role": "system", "content": _PLANNER_PROMPT},
            {
                "role": "user",
                "content": f"Recent History:\n{history_block}\n\nLatest Question:\n{question.strip()}",
            },
        ]
        timeout_s = float(getattr(self._settings, "rag_planner_timeout_seconds", 3.0))

        try:
            response = await asyncio.wait_for(
                self._llm_client.create_chat_completion(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=250,
                ),
                timeout=timeout_s,
            )
            content = response.choices[0].message.content or ""
            llm_plan = self._parse_llm_plan(content, heuristic_plan)
            if llm_plan is not None:
                llm_plan.planning_ms = max(0.0, (time.perf_counter() - t_start) * 1000.0)
                return llm_plan
        except asyncio.TimeoutError:
            logger.warning(
                "LLM query planner timed out after %.2fs; falling back to heuristic plan.",
                timeout_s,
            )
        except Exception:
            logger.warning(
                "LLM query planner failed; falling back to heuristic plan.",
                exc_info=True,
            )

        heuristic_plan.planning_ms = max(0.0, (time.perf_counter() - t_start) * 1000.0)
        return heuristic_plan
