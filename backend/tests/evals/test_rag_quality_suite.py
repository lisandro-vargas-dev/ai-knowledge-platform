"""Offline 8-scenario deterministic quality evaluation suite for the OP RAG pipeline.

Validates ingestion -> Chunk #0 metadata Ficha -> NFKD bilingual lexical/hybrid retrieval
-> selective query planning -> multi-query RRF & reranking -> neighbor window expansion
-> citation grounding/sanitization -> abstention gating -> multi-tenant isolation.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models.conversation import ChatMessage, Conversation
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.schemas.rag import RAGMetrics, RAGQueryRequest
from app.services.hybrid_search_service import HybridSearchService
from app.services.rag_service import RAGService
from app.services.vector_search_service import VectorSearchService

pytestmark = pytest.mark.anyio


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        event_name = ""
        data_raw = ""
        for line in lines:
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_raw = line.removeprefix("data:").strip()
        if event_name and data_raw:
            events.append((event_name, json.loads(data_raw)))
    return events


async def _create_workspace(async_client: AsyncClient, name: str) -> str:
    res = await async_client.post("/workspaces", json={"name": name})
    assert res.status_code == 201
    return str(res.json()["id"])


async def _upload_text_doc(
    async_client: AsyncClient,
    workspace_id: str,
    filename: str,
    content: str,
    *,
    on_duplicate: str = "reject",
) -> dict[str, Any]:
    res = await async_client.post(
        f"/workspaces/{workspace_id}/documents/upload?on_duplicate={on_duplicate}",
        files={"file": (filename, content.encode("utf-8"), "text/markdown")},
    )
    assert res.status_code == 201, res.text
    return res.json()


class TestOfflineRAGQualitySuite:
    """End-to-end offline deterministic RAG evaluation scenarios (1..8)."""

    async def test_eval_01_metadata_author_and_structure_uses_chunk_zero_ficha(
        self, async_client: AsyncClient
    ) -> None:
        """Eval 1: Author & TOC structure query guarantees Chunk #0 injection and accurate citations."""
        ws_id = await _create_workspace(async_client, "Eval01 Metadata WS")
        book_md = (
            "# Arquitectura de Redes Críticas\n"
            "Autor: Dra. Valeria Mendoza\n"
            "Institución: Centro Ibérico de Infraestructura\n\n"
            "## Índice de Contenidos\n"
            "- Capítulo 1: Topología Resiliente\n"
            "- Capítulo 2: Protocolos de Conmutación\n"
            "- Capítulo 3: Auditoría de Latencia\n\n"
            "## Capítulo 1 Topología Resiliente\n"
            "Los anillos redundantes evitan cortes de fibra en nodos regionales.\n\n"
            "## Capítulo 2 Protocolos de Conmutación\n"
            "MPLS reduce la pérdida de paquetes por debajo de cinco milisegundos.\n"
        )
        await _upload_text_doc(async_client, ws_id, "redes_criticas.md", book_md)

        res = await async_client.post(
            f"/workspaces/{ws_id}/rag",
            json={
                "question": "¿Quién es el autor y qué capítulos tiene el documento?",
                "search_mode": "hybrid",
            },
        )
        assert res.status_code == 200
        payload = res.json()
        metrics = RAGMetrics.model_validate(payload["metrics"])

        assert metrics.chunk_zero_injected is True
        assert payload["context_found"] is True
        assert payload["sources"][0]["chunk_index"] == 0
        assert "Valeria Mendoza" in payload["sources"][0]["content"]
        assert "Capítulo 2" in payload["sources"][0]["content"]
        assert "[Source 1]" in payload["answer"]

    async def test_eval_02_accent_folded_spanish_entity_retrieval(
        self, async_client: AsyncClient
    ) -> None:
        """Eval 2: Unaccented Spanish queries retrieve accented proper nouns accurately."""
        ws_id = await _create_workspace(async_client, "Eval02 Accents WS")
        report_md = (
            "# Informe de Inspección Técnica\n"
            "Autor: Carlos Ñúñez\n\n"
            "## Auditoría Energética\n"
            "El ingeniero Martín López supervisó la Fábrica Tecnológica de Córdoba "
            "y validó la calibración acústica sin desviaciones.\n\n"
            "## Compras Generales\n"
            "Se adquirieron suministros básicos de papelería y mobiliario estándar.\n"
        )
        await _upload_text_doc(async_client, ws_id, "inspeccion.md", report_md)

        res = await async_client.post(
            f"/workspaces/{ws_id}/rag",
            json={
                "question": "Que superviso Martin Lopez en la Fabrica Tecnologica",
                "search_mode": "hybrid",
            },
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["context_found"] is True
        assert any("Martín López" in src["content"] for src in payload["sources"])
        assert "Martín López" in payload["answer"] or "calibración acústica" in payload["answer"]

    async def test_eval_03_cross_chunk_continuity_with_neighbor_window_expansion(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        """Eval 3: Multi-paragraph section expands ±1 neighbor chunks without merging Chunk #0."""
        ws_id = await _create_workspace(async_client, "Eval03 Neighbor WS")
        para_a = "Condición operativa inicial: " + ("registro detallado de presión estable " * 25)
        para_b = (
            "Conclusión verificada en segunda mitad: "
            + ("evaluación térmica sostenida en cámara sellada " * 18)
            + "Marcador final PROTOCOLO_OMEGA_9918 para verificación continua."
        )
        long_doc = (
            "# Manual Técnico de Planta\n\n"
            "## Capítulo 2 Operación Sellada\n"
            f"{para_a}\n\n{para_b}\n\n"
            "## Capítulo 3 Mantenimiento Anual\n"
            "El mantenimiento preventivo ocurre cada noviembre con parada programada.\n"
        )
        uploaded = await _upload_text_doc(async_client, ws_id, "planta.md", long_doc)

        chunks_res = await async_client.get(
            f"/workspaces/{ws_id}/documents/{uploaded['id']}/chunks?limit=50"
        )
        assert chunks_res.status_code == 200
        chunks = chunks_res.json()["items"]
        # Ensure body of Chapter 2 was split into >= 2 chunks beyond Chunk #0
        cap2_chunks = [
            c
            for c in chunks
            if c["chunk_index"] >= 1
            and "Capítulo 2 Operación Sellada"
            in str((c.get("metadata_json") or {}).get("section_heading") or "")
        ]
        assert len(cap2_chunks) >= 2

        res = await async_client.post(
            f"/workspaces/{ws_id}/rag",
            json={
                "question": "What does PROTOCOLO_OMEGA_9918 verify?",
                "search_mode": "lexical",
                "top_k": 1,
            },
        )
        assert res.status_code == 200
        payload = res.json()
        metrics = RAGMetrics.model_validate(payload["metrics"])

        assert metrics.neighbor_expanded_count >= 1
        assert payload["sources"][0]["metadata_json"]["neighbor_expanded"] is True
        # Neighbor expansion stays strictly within body chunks (index >= 1)
        expanded_range = payload["sources"][0]["metadata_json"]["expanded_chunk_range"]
        assert expanded_range[0] >= 1

    async def test_eval_04_composite_multi_part_retrieves_from_distinct_documents(
        self, async_client: AsyncClient
    ) -> None:
        """Eval 4: Composite two-part question plans sub-queries across both corpus documents."""
        ws_id = await _create_workspace(async_client, "Eval04 Composite WS")
        await _upload_text_doc(
            async_client,
            ws_id,
            "energia_solar.md",
            "# Plan Solar\n\n## Metas\nLa política solar fija generar 450 MW fotovoltaicos antes de 2028.\n",
        )
        await _upload_text_doc(
            async_client,
            ws_id,
            "gestion_hidrica.md",
            "# Plan Hídrico\n\n## Metas\nEl programa hídrico reduce pérdidas urbanas en un 32% mediante telemetría.\n",
        )

        res = await async_client.post(
            f"/workspaces/{ws_id}/rag",
            json={
                "question": "¿Cuál es la meta de energía solar? ¿Y cómo reduce pérdidas el programa hídrico?",
                "search_mode": "hybrid",
            },
        )
        assert res.status_code == 200
        payload = res.json()
        metrics = RAGMetrics.model_validate(payload["metrics"])

        assert metrics.query_type == "composite_multi_part"
        assert len(metrics.sub_queries) >= 2
        retrieved_docs = {src["document_name"] for src in payload["sources"]}
        assert retrieved_docs == {"energia_solar.md", "gestion_hidrica.md"}

    async def test_eval_05_conversational_followup_resolves_entity_across_turns(
        self, async_client: AsyncClient
    ) -> None:
        """Eval 5: Ambiguous pronoun follow-up resolves prior entity from conversation memory."""
        ws_id = await _create_workspace(async_client, "Eval05 Followup WS")
        await _upload_text_doc(
            async_client,
            ws_id,
            "biografia_proyectos.md",
            (
                "# Registro Directivo\n\n"
                "## Proyectos de Córdoba\n"
                "Elena Vance dirigió el Proyecto Helios en Córdoba durante 2024.\n"
                "Para 2025, Elena Vance aprobó un presupuesto de 8.5 millones de euros.\n\n"
                "## Proyectos de Sevilla\n"
                "Marco Silva coordinó el puente fluvial de Sevilla con 3 millones.\n"
            ),
        )
        conv_res = await async_client.post("/conversations", json={"workspace_id": ws_id})
        assert conv_res.status_code == 201
        conv_id = conv_res.json()["id"]

        turn1 = await async_client.post(
            f"/workspaces/{ws_id}/rag",
            json={
                "question": "¿Qué proyecto dirigió Elena Vance en Córdoba?",
                "conversation_id": conv_id,
                "search_mode": "lexical",
            },
        )
        assert turn1.status_code == 200

        turn2 = await async_client.post(
            f"/workspaces/{ws_id}/rag",
            json={
                "question": "¿Y qué presupuesto aprobó ella en 2025?",
                "conversation_id": conv_id,
                "search_mode": "lexical",
            },
        )
        assert turn2.status_code == 200
        payload2 = turn2.json()
        metrics2 = RAGMetrics.model_validate(payload2["metrics"])

        assert metrics2.query_type == "conversational_followup"
        assert any("Elena Vance" in sq for sq in metrics2.sub_queries)
        assert any("8.5 millones" in src["content"] for src in payload2["sources"])

    async def test_eval_06_out_of_scope_query_gated_by_calibrated_relevance_floor(
        self, db_session: AsyncSession, test_user: Any
    ) -> None:
        """Eval 6: Calibrated relevance floor (0.22 dense / 0.40 lexical) blocks off-topic noise."""
        ws = Workspace(name="Eval06 Abstention WS", owner_id=test_user.id)
        db_session.add(ws)
        await db_session.flush()

        doc = Document(
            workspace_id=ws.id,
            filename="panaderia.md",
            file_type="md",
            status="indexed",
        )
        db_session.add(doc)
        await db_session.flush()

        doc_vec = [1.0, 0.0] + [0.0] * 1534
        db_session.add(
            DocumentChunk(
                document_id=doc.id,
                chunk_index=1,
                content="Receta de pan artesanal con masa madre, harina de fuerza y fermentación lenta.",
                char_count=82,
                token_count=14,
                embedding=doc_vec,
            )
        )
        await db_session.commit()

        off_topic_vec = [0.05, 0.99] + [0.0] * 1534
        mock_embed = AsyncMock()
        mock_embed.generate_embeddings.return_value = [off_topic_vec]
        mock_embed.generate_embedding.return_value = off_topic_vec

        settings = Settings(
            openai_api_key="sk-eval-prod-key",
            embedding_provider="openai",
            rag_min_dense_similarity=0.22,
            rag_min_lexical_score=0.40,
        )
        vss = VectorSearchService(embedding_service=mock_embed)
        hs = HybridSearchService(vector_search_service=vss, settings=settings)

        mock_chat = AsyncMock()
        mock_chat.complete.return_value = MagicMock(
            message="No relevant information was found in the workspace documents.",
            model="gpt-4o-mini",
            usage=None,
        )
        rag = RAGService(
            vector_search_service=vss,
            hybrid_search_service=hs,
            chat_service=mock_chat,
            settings=settings,
        )

        res = await rag.answer_question(
            session=db_session,
            workspace_id=ws.id,
            request=RAGQueryRequest(question="What is the melting point of titanium alloy?"),
        )
        assert res.context_found is False
        assert res.sources == []
        assert res.metrics is not None
        assert res.metrics.chunks_retrieved == 0
        sent_messages = mock_chat.complete.call_args.args[0].messages
        assert "No relevant documents or information were found" in sent_messages[0].content

    async def test_eval_07_hallucinated_citations_stripped_in_streaming_and_persistence(
        self, async_client: AsyncClient, db_session: AsyncSession
    ) -> None:
        """Eval 7: Invalid out-of-range [Source N] markers are stripped mid-stream & in DB."""
        ws_id = await _create_workspace(async_client, "Eval07 Citations WS")
        await _upload_text_doc(
            async_client,
            ws_id,
            "normativa.md",
            "# Normativa Seguridad\n\n## Acceso\nEl acceso requiere autenticación multifactor obligatoria.\n",
        )

        from app.main import app
        from app.routers.rag import get_rag_service

        async def _hallucinating_stream(_req: Any) -> AsyncGenerator[str, None]:
            for chunk in [
                "Se exige MFA [Sou",
                "rce 1]. Además [Sou",
                "rce 99] inventado y [Fuen",
                "te 0] o mezcla [Source 1, 42].",
            ]:
                yield chunk

        fake_chat = MagicMock()
        fake_chat.stream = MagicMock(side_effect=_hallucinating_stream)
        rag_override = RAGService(chat_service=fake_chat)
        app.dependency_overrides[get_rag_service] = lambda: rag_override
        try:
            async with async_client.stream(
                "POST",
                f"/workspaces/{ws_id}/rag/stream",
                json={"question": "¿Qué exige el acceso?", "search_mode": "lexical"},
            ) as resp:
                assert resp.status_code == 200
                conv_id = resp.headers["x-conversation-id"]
                raw_sse = (await resp.aread()).decode("utf-8")
        finally:
            app.dependency_overrides.pop(get_rag_service, None)

        events = _parse_sse(raw_sse)
        streamed = "".join(data["token"] for name, data in events if name == "token")
        metrics_payload = next(data for name, data in events if name == "metrics")
        metrics = RAGMetrics.model_validate(metrics_payload)

        assert "[Source 1]" in streamed
        assert "[Source 99]" not in streamed
        assert "[Fuente 0]" not in streamed
        assert "42" not in streamed
        assert metrics.invalid_citations_stripped >= 3

        rows = list(
            (
                await db_session.execute(
                    select(ChatMessage)
                    .join(Conversation, ChatMessage.conversation_id == Conversation.id)
                    .where(Conversation.id == uuid.UUID(conv_id))
                    .order_by(ChatMessage.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 2
        assert "[Source 99]" not in rows[1].content
        assert "[Fuente 0]" not in rows[1].content

    async def test_eval_08_multi_tenant_isolation_and_duplicate_conflict_replacement(
        self, async_client: AsyncClient
    ) -> None:
        """Eval 8: Workspaces stay strictly isolated and duplicate SHA-256 uploads enforce 409/replace."""
        ws_a = await _create_workspace(async_client, "Eval08 Tenant A")
        ws_b = await _create_workspace(async_client, "Eval08 Tenant B")

        secret_doc = "# Confidencial\nLa clave secreta exclusiva es AURORA_ZETA_9981.\n"
        public_doc = "# Guía Pública\nLa guía operativa cubre horarios estándar.\n"

        await _upload_text_doc(async_client, ws_a, "secreto_a.md", secret_doc)
        doc_b = await _upload_text_doc(async_client, ws_b, "publico_b.md", public_doc)

        # Workspace B must never surface Workspace A content
        rag_b = await async_client.post(
            f"/workspaces/{ws_b}/rag",
            json={"question": "AURORA_ZETA_9981", "search_mode": "lexical"},
        )
        assert rag_b.status_code == 200
        assert rag_b.json()["sources"] == []

        # Exact duplicate upload to Workspace B fails cleanly with 409 Conflict
        dup_res = await async_client.post(
            f"/workspaces/{ws_b}/documents/upload",
            files={"file": ("publico_b_copia.md", public_doc.encode("utf-8"), "text/markdown")},
        )
        assert dup_res.status_code == 409
        detail = dup_res.json()["detail"]
        assert detail["existing_document_id"] == doc_b["id"]
        assert detail["filename"] == "publico_b.md"

        # Replacing duplicate atomically preserves 1 indexed document in Workspace B
        replaced = await _upload_text_doc(
            async_client, ws_b, "publico_b.md", public_doc, on_duplicate="replace"
        )
        assert replaced["id"] != doc_b["id"]
        docs_list = (await async_client.get(f"/workspaces/{ws_b}/documents")).json()["items"]
        assert len(docs_list) == 1
