"""
AsyncOrchestrator — async-native port of GraphRAGPipeline.run().

Stage-by-stage parity with the existing sync pipeline:

    -2  Session memory load (async — SessionManager directly)
    -1  Medical query analyzer (async — OpenRouter JSON mode)
     0  Routing decision (pure)
     1  Pinecone retrieval (sync client → asyncio.to_thread)
     2  Entity extraction (pure / CPU)
     3  Neo4j traversal (sync driver → asyncio.to_thread)
   3.5  Episodic memory context (async-native)
     4  OpenRouter answer (async non-streaming; streaming path in stream())
     5  Episodic ingest (async-native, fire-and-forget)
    5b  Session save (async)

The orchestrator never holds Pinecone/Neo4j connections itself — it borrows
them from AppContainer. State is request-scoped (request_id, session, ...).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.core.exceptions import AppError, UpstreamUnavailable
from app.services.memory.session import (
    assemble_memory_payload,
    build_retrieval_query,
    load_session,
    save_after_turn,
)
from graphrag.query_understanding import (
    RoutingMode,
    decide_routing,
    get_config,
    is_trivial_input,
)

if TYPE_CHECKING:
    from app.container import AppContainer
    from app.identity import IdentityContext
    from app.services.media.types import MediaAttachment
    from app.specialty.models import SpecialtyConfig
    from graphrag.schemas.blocks import Block

logger = logging.getLogger(__name__)


@dataclass
class ChatResult:
    answer: str
    session_id: str
    request_id: str
    analysis: dict[str, Any] | None = None
    timing_ms: dict[str, int] = field(default_factory=dict)
    routing: dict[str, Any] = field(default_factory=dict)
    followup_questions: list[str] = field(default_factory=list)
    show_doctor_summary: bool = False
    suggested_specialty: "SuggestedSpecialtyData | None" = None
    complaint_label: str | None = None


class AsyncOrchestrator:
    def __init__(self, container: AppContainer) -> None:
        self._c = container

    # ------------------------------------------------------------------
    # Public — non-streaming
    # ------------------------------------------------------------------

    async def run(
        self,
        *,
        query: str,
        identity: IdentityContext,
        media: MediaAttachment | None = None,
        specialty_config: SpecialtyConfig | None = None,
    ) -> ChatResult:
        """
        Run one full pipeline turn.

        Identity is carried by ``identity`` (patient + session + request id); the
        raw id strings are extracted here at the boundary for the existing stores.

        ``media`` (optional) folds an uploaded image into the turn: its raw parts
        are sent to the answer LLM (photo route only), its extracted text is
        injected as answer context, and a metadata-only note is recorded in
        memory. When ``media`` is None this is the unchanged text-only flow.

        ``specialty_config`` is the ALREADY-RESOLVED SpecialtyConfig (persona,
        gatekeeper prompt, PMS source_service, Pinecone account/namespace via
        the retriever factory). Resolution (including rejecting an unknown
        specialty string) happens once, at the HTTP route boundary
        (app/api/routes/chat.py), before any streaming response begins —
        never here. ``None`` resolves to "general_medicine" internally (the
        original, unparameterized behavior), so a caller that omits it (any
        internal/test caller) is unaffected.
        """
        session_id = identity.session_id
        user_id = identity.user_id
        request_id = identity.request_id
        specialty_config = specialty_config or self._c.specialty_registry.get(None)

        timing: dict[str, int] = {}
        t0 = time.monotonic()

        # Stage -2: Session memory
        with _Stage("session_load", timing):
            bundle = await load_session(self._c.session_manager, session_id, user_id=user_id)

        session = bundle.session
        wm = bundle.working_memory
        memory_query_text = build_retrieval_query(query, wm)
        analyzer_input = memory_query_text if (wm.turn_count or wm.has_summary) else query

        # Stage -1: Gatekeeper analyzer
        trivial_skip = is_trivial_input(query) and wm.turn_count > 0
        if trivial_skip:
            analysis: dict[str, Any] = {}
        else:
            with _Stage("analyze", timing):
                analysis = await self._c.analyzer.aanalyze(
                    analyzer_input, system_prompt=specialty_config.gatekeeper_system_prompt
                )

        # Short-circuit: refuse / emergency_redirect
        final_action = (analysis or {}).get("final_action")
        if analysis and "error" not in analysis and final_action in {"refuse", "emergency_redirect", "mental_health_crisis"}:
            msg = _canned_message(final_action)
            await save_after_turn(
                self._c.session_manager,
                session=session,
                user_query=query,
                assistant_answer=msg,
                analysis=analysis,
                query_type="emergency" if final_action in {"emergency_redirect", "mental_health_crisis"} else "unknown",
                user_id=user_id,
            )
            timing["total"] = int((time.monotonic() - t0) * 1000)
            return ChatResult(
                answer=msg,
                session_id=session_id,
                request_id=request_id,
                analysis=analysis,
                timing_ms=timing,
                routing={"mode": "short_circuit", "intent": final_action},
            )

        followup_questions = self._extract_followups(analysis)

        # A concluded turn (gathering done / confident) trips the sticky
        # doctor-summary flag so /chat clients can offer the SOAP export.
        from graphrag.domain.messages import is_terminal_turn

        elapsed = session.total_messages
        if is_terminal_turn(turn_count=elapsed, analysis=analysis) or _should_consolidate(
            wm, analysis, self._c.settings, total_messages=elapsed
        ):
            session.doctor_summary_ready = True

        # Rewritten query (if analyzer suggested one)
        rewritten = (analysis or {}).get("rewritten_query")
        active_query = (
            rewritten.strip() if rewritten and rewritten.strip() and rewritten != query else query
        )

        # Stage 0: Routing
        routing_mode, query_type = decide_routing(
            analysis=analysis, wm=wm, raw_query=query
        )
        cfg = get_config(query_type)
        intent_str = (analysis or {}).get("intent") or "unknown"
        vector_top_k, reranker_top_k, graph_hops = _route_budget(routing_mode, cfg)

        # Stage 1: Pinecone (sync client → thread)
        # Resolved via the retriever factory, not self._c.vector_retriever
        # directly: Request -> specialty_config -> resolve_pinecone_account()
        # -> (retriever, namespace). No specialty-name branching here.
        retrieval_query_text = build_retrieval_query(active_query, wm)
        if vector_top_k > 0:
            retriever, namespace = self._c.vector_retriever_factory.resolve(specialty_config)
            with _Stage("vector_retrieve", timing):
                matches = await asyncio.to_thread(
                    retriever.retrieve,
                    retrieval_query_text,
                    vector_top_k,
                    reranker_top_k,
                    namespace=namespace,
                )
        else:
            matches = []

        # Stage 2: Entity extraction (pure)
        from graphrag.processors.entity_processor import EntityProcessor  # local: keep import light
        processor = EntityProcessor()
        vector_context_str, extracted_entities, _ = processor.process_matches(
            matches,
            priority_entity_types=cfg.priority_entity_types,
            boost_drug_pairs=cfg.boost_drug_pairs,
            query=retrieval_query_text,
        )

        # Stage 3: Neo4j (sync driver → thread)
        if self._c.settings.GRAPH_RETRIEVAL_ENABLED and graph_hops > 0 and extracted_entities:
            with _Stage("graph_retrieve", timing):
                graph_lines = await asyncio.to_thread(
                    self._c.kg_retriever.retrieve_relations,
                    extracted_entities,
                    graph_hops,
                    20,
                )
            graph_context_str = (
                "\n".join(f"- {g}" for g in graph_lines) if graph_lines else "No relevant relations found."
            )
        else:
            graph_context_str = ""

        # Stage 3.5: Episodic memory context (async-native)
        episodic_context_str = ""
        if user_id and self._c.episodic is not None:
            with _Stage("episodic_context", timing):
                episodic_context_str = await self._load_episodic_context(
                    user_id=user_id, query_text=retrieval_query_text
                )

        # Authoritative demographics — supplied by the Backend on the request and
        # read ONCE. The object drives both the injected block and suppression of
        # conflicting conversational age/sex in the session-state block (the
        # Backend is the source of truth).
        demo = await self._load_demographics(identity)
        authoritative = _authoritative_demographic_fields(demo)

        # Stage 4: LLM answer
        memory_payload = assemble_memory_payload(
            wm=wm,
            user_query=query,
            query_type=intent_str,
            goal=cfg.goal,
            vector_context=vector_context_str,
            graph_context=graph_context_str,
            authoritative_demographics=authoritative,
        )
        combined_memory = memory_payload.memory_context
        if episodic_context_str:
            combined_memory = episodic_context_str.strip() + "\n\n" + combined_memory

        from app.services.demographics import render_demographic_block

        demographic_context = render_demographic_block(demo, analysis, query)
        _profile = self._health_profile_block(identity, analysis, query)
        demographic_context = '\n\n'.join(
            part for part in (demographic_context, _profile) if part
        )

        with _Stage("llm", timing):
            answer = await self._answer_async(
                query=query,
                memory_context=combined_memory,
                conversation_history=memory_payload.conversation_context,
                vector_context=vector_context_str,
                graph_context=graph_context_str,
                query_type=intent_str,
                goal=cfg.goal,
                risk_level=str((analysis or {}).get("risk_level") or "none"),
                media_context=media.context_text if media else "",
                media=media.parts if media else None,
                demographic_context=demographic_context,
                specialty_persona=specialty_config.persona,
            )

        if followup_questions and answer:
            followup_block = (
                "\n\n---\n**To help me give you a more precise answer next time, "
                "could you also share:**\n"
                + "\n".join(f"- {q}" for q in followup_questions)
            )
            answer = answer + followup_block

        # Memory records the upload as a metadata-only note (caption/findings/
        # type), NEVER the raw bytes — see app/services/media.
        stored_query = f"{query}\n\n{media.memory_note}" if media else query

        # Stage 5: Episodic ingest (fire-and-forget; never blocks response)
        if user_id and self._c.episodic is not None:
            asyncio.create_task(
                self._ingest_episodic_safe(
                    identity=identity, utterance=stored_query, specialty_config=specialty_config
                )
            )

        # Stage 5b: Session save
        with _Stage("session_save", timing):
            await save_after_turn(
                self._c.session_manager,
                session=session,
                user_query=stored_query,
                assistant_answer=answer or "",
                analysis=analysis or {},
                query_type=query_type.value,
                user_id=user_id,
            )

        timing["total"] = int((time.monotonic() - t0) * 1000)

        return ChatResult(
            answer=answer or "",
            session_id=session_id,
            request_id=request_id,
            analysis=analysis or None,
            timing_ms=timing,
            routing={
                "mode": routing_mode.value,
                "intent": intent_str,
                "query_type": query_type.value,
                "vector_top_k": vector_top_k,
                "graph_hops": graph_hops,
            },
            followup_questions=followup_questions,
            show_doctor_summary=session.doctor_summary_ready,
            suggested_specialty=_extract_suggested_specialty(
                analysis,
                current_specialty=specialty_config.key,
                relevance_threshold=specialty_config.relevance_threshold,
                total_messages=elapsed,
            ),
            complaint_label=derive_complaint_label(analysis),
        )

    # ------------------------------------------------------------------
    # Public — streaming (filled in by phase 3)
    # ------------------------------------------------------------------

    async def stream(
        self,
        *,
        query: str,
        identity: IdentityContext,
        specialty_config: SpecialtyConfig | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Yield SSE-shaped events as the pipeline progresses.

        Event types:
            meta   — pipeline metadata (routing, timing of pre-LLM stages)
            chunk  — one piece of streamed model output
            done   — final event with total timing + assistant_answer
            error  — terminal error event (also ends the stream)

        The pre-LLM stages run exactly as in run(); only Stage 4 changes
        from a single await to an async iterator. After the stream ends we
        run session_save + fire-and-forget episodic ingest just like run().

        See run()'s docstring for ``specialty_config`` resolution semantics —
        it is resolved (and an unknown specialty string rejected) once, at
        the HTTP route boundary, before this generator starts.
        """
        from app.services.llm.streaming import stream_openrouter_tokens
        from graphrag.config.settings import settings as cfg
        from graphrag.llm.openrouter_client import DEFAULT_MODEL

        session_id = identity.session_id
        user_id = identity.user_id
        request_id = identity.request_id
        specialty_config = specialty_config or self._c.specialty_registry.get(None)

        timing: dict[str, int] = {}
        t0 = time.monotonic()

        # ------------------------------------------------------------------
        # Pre-LLM stages (identical to run())
        # ------------------------------------------------------------------
        try:
            with _Stage("session_load", timing):
                bundle = await load_session(self._c.session_manager, session_id, user_id=user_id)
            session = bundle.session
            wm = bundle.working_memory
            memory_query_text = build_retrieval_query(query, wm)
            analyzer_input = memory_query_text if (wm.turn_count or wm.has_summary) else query

            trivial_skip = is_trivial_input(query) and wm.turn_count > 0
            if trivial_skip:
                analysis: dict[str, Any] = {}
            else:
                with _Stage("analyze", timing):
                    analysis = await self._c.analyzer.aanalyze(
                        analyzer_input, system_prompt=specialty_config.gatekeeper_system_prompt
                    )

            final_action = (analysis or {}).get("final_action")
            if analysis and "error" not in analysis and final_action in {"refuse", "emergency_redirect", "mental_health_crisis"}:
                msg = _canned_message(final_action)
                await save_after_turn(
                    self._c.session_manager,
                    session=session,
                    user_query=query,
                    assistant_answer=msg,
                    analysis=analysis,
                    query_type="emergency" if final_action in {"emergency_redirect", "mental_health_crisis"} else "unknown",
                    user_id=user_id,
                )
                yield {"type": "chunk", "data": msg}
                timing["total"] = int((time.monotonic() - t0) * 1000)
                yield {"type": "done", "timing_ms": timing}
                return

            followup_questions = self._extract_followups(analysis)
            rewritten = (analysis or {}).get("rewritten_query")
            active_query = (
                rewritten.strip() if rewritten and rewritten.strip() and rewritten != query else query
            )

            routing_mode, query_type = decide_routing(
                analysis=analysis, wm=wm, raw_query=query
            )
            route_cfg = get_config(query_type)
            intent_str = (analysis or {}).get("intent") or "unknown"
            vector_top_k, reranker_top_k, graph_hops = _route_budget(routing_mode, route_cfg)

            retrieval_query_text = build_retrieval_query(active_query, wm)
            if vector_top_k > 0:
                retriever, namespace = self._c.vector_retriever_factory.resolve(specialty_config)
                with _Stage("vector_retrieve", timing):
                    matches = await asyncio.to_thread(
                        retriever.retrieve,
                        retrieval_query_text,
                        vector_top_k,
                        reranker_top_k,
                        namespace=namespace,
                    )
            else:
                matches = []

            from graphrag.processors.entity_processor import EntityProcessor
            processor = EntityProcessor()
            vector_context_str, extracted_entities, _ = processor.process_matches(
                matches,
                priority_entity_types=route_cfg.priority_entity_types,
                boost_drug_pairs=route_cfg.boost_drug_pairs,
                query=retrieval_query_text,
            )

            if self._c.settings.GRAPH_RETRIEVAL_ENABLED and graph_hops > 0 and extracted_entities:
                with _Stage("graph_retrieve", timing):
                    graph_lines = await asyncio.to_thread(
                        self._c.kg_retriever.retrieve_relations,
                        extracted_entities, graph_hops, 20,
                    )
                graph_context_str = (
                    "\n".join(f"- {g}" for g in graph_lines)
                    if graph_lines else "No relevant relations found."
                )
            else:
                graph_context_str = ""

            episodic_context_str = ""
            if user_id and self._c.episodic is not None:
                with _Stage("episodic_context", timing):
                    episodic_context_str = await self._load_episodic_context(
                        user_id=user_id, query_text=retrieval_query_text
                    )

            demo = await self._load_demographics(identity)
            authoritative = _authoritative_demographic_fields(demo)
            memory_payload = assemble_memory_payload(
                wm=wm,
                user_query=query,
                query_type=intent_str,
                goal=route_cfg.goal,
                vector_context=vector_context_str,
                graph_context=graph_context_str,
                authoritative_demographics=authoritative,
            )
            combined_memory = memory_payload.memory_context
            if episodic_context_str:
                combined_memory = episodic_context_str.strip() + "\n\n" + combined_memory

            # Tell the client what's about to happen so a UI can show status.
            yield {
                "type": "meta",
                "data": {
                    "routing": {
                        "mode": routing_mode.value,
                        "intent": intent_str,
                        "query_type": query_type.value,
                    },
                    "timing_ms": dict(timing),
                },
            }

            # ------------------------------------------------------------------
            # Stage 4: streaming LLM answer
            # ------------------------------------------------------------------
            from app.services.demographics import render_demographic_block

            demographic_context = render_demographic_block(demo, analysis, query)
            _profile = self._health_profile_block(identity, analysis, query)
            demographic_context = '\n\n'.join(
                part for part in (demographic_context, _profile) if part
            )
            system_prompt, user_prompt = _compose_answer_prompts(
                query=query,
                memory_context=combined_memory,
                conversation_history=memory_payload.conversation_context,
                vector_context=vector_context_str,
                graph_context=graph_context_str,
                query_type=intent_str,
                risk_level=str((analysis or {}).get("risk_level") or "none"),
                demographic_context=demographic_context,
                specialty_persona=specialty_config.persona,
            )

            llm_t0 = time.monotonic()
            answer_chunks: list[str] = []
            from graphrag.text.sanitize import strip_emojis

            async for piece in stream_openrouter_tokens(
                model=cfg.ANSWER_MODEL or DEFAULT_MODEL,
                system_instruction=system_prompt,
                user_prompt=user_prompt,
                temperature=0.2,
            ):
                # Same backstop as _answer_async, applied per streamed token so
                # the live SSE text is clean too, not just the persisted copy.
                piece = strip_emojis(piece) or ""
                answer_chunks.append(piece)
                yield {"type": "chunk", "data": piece}
            timing["llm"] = int((time.monotonic() - llm_t0) * 1000)

            answer = "".join(answer_chunks)
            if followup_questions and answer:
                followup_block = (
                    "\n\n---\n**To help me give you a more precise answer next time, "
                    "could you also share:**\n"
                    + "\n".join(f"- {q}" for q in followup_questions)
                )
                yield {"type": "chunk", "data": followup_block}
                answer = answer + followup_block

            # ------------------------------------------------------------------
            # Post-stream: ingest + session save (don't block the done event)
            # ------------------------------------------------------------------
            if user_id and self._c.episodic is not None:
                asyncio.create_task(
                    self._ingest_episodic_safe(
                        identity=identity, utterance=query, specialty_config=specialty_config
                    )
                )

            with _Stage("session_save", timing):
                await save_after_turn(
                    self._c.session_manager,
                    session=session,
                    user_query=query,
                    assistant_answer=answer,
                    analysis=analysis or {},
                    query_type=query_type.value,
                    user_id=user_id,
                )

            suggested = _extract_suggested_specialty(
                analysis,
                current_specialty=specialty_config.key,
                relevance_threshold=specialty_config.relevance_threshold,
                total_messages=session.total_messages,
            )
            timing["total"] = int((time.monotonic() - t0) * 1000)
            yield {
                "type": "done",
                "timing_ms": timing,
                "suggested_specialty": suggested.model_dump() if suggested else None,
                "complaint_label": derive_complaint_label(analysis),
            }

        except Exception as exc:
            logger.error(
                "Streaming pipeline failed (error_type=%s)",
                type(exc).__name__,
            )
            if isinstance(exc, AppError):
                error_code = exc.code
                error_message = exc.message
            else:
                error_code = "PIPELINE_ERROR"
                error_message = (
                    "Sorry — something went wrong while generating the answer. "
                    "Please try again."
                )
            yield {
                "type": "error",
                "error": {
                    "code": error_code,
                    "message": error_message,
                },
            }

    # ------------------------------------------------------------------
    # Public — streaming typed UI blocks (NDJSON transport)
    # ------------------------------------------------------------------

    async def stream_blocks(
        self,
        *,
        query: str,
        identity: IdentityContext,
        specialty_config: SpecialtyConfig | None = None,
    ) -> AsyncIterator[Block]:
        """
        STAGE-4 answer as a stream of validated UI blocks.

        Same pre-LLM stages as run()/stream(); STAGE 4 streams OpenRouter tokens
        through the per-line block validator (partial recovery) and yields
        Block objects as they validate — the first block reaches the client
        without buffering the whole answer. refuse / emergency short-circuits
        yield canned builder blocks instead of calling the LLM. The route
        encodes each Block as one NDJSON line.

        See run()'s docstring for ``specialty_config`` resolution semantics.
        """
        from app.services.llm.streaming import stream_openrouter_tokens
        from graphrag.config.settings import settings as cfg
        from graphrag.domain.messages import canned_blocks_for, is_terminal_turn
        from graphrag.llm.openrouter_client import DEFAULT_MODEL
        from graphrag.processors.entity_processor import EntityProcessor
        from graphrag.validators.answer_validator import aiter_blocks, render_blocks_text

        session_id = identity.session_id
        user_id = identity.user_id
        request_id = identity.request_id
        specialty_config = specialty_config or self._c.specialty_registry.get(None)

        emitted: list[Block] = []
        try:
            bundle = await load_session(self._c.session_manager, session_id, user_id=user_id)
            session = bundle.session
            wm = bundle.working_memory
            memory_query_text = build_retrieval_query(query, wm)
            analyzer_input = memory_query_text if (wm.turn_count or wm.has_summary) else query

            trivial_skip = is_trivial_input(query) and wm.turn_count > 0
            if trivial_skip:
                analysis: dict[str, Any] = {}
            else:
                analysis = await self._c.analyzer.aanalyze(
                    analyzer_input, system_prompt=specialty_config.gatekeeper_system_prompt
                )

            # Canned short-circuit — refuse / emergency. NDJSON blocks, no LLM.
            final_action = (analysis or {}).get("final_action")
            if analysis and "error" not in analysis and final_action in {"refuse", "emergency_redirect", "mental_health_crisis"}:
                for block in canned_blocks_for(final_action):
                    emitted.append(block)
                    yield block
                await save_after_turn(
                    self._c.session_manager,
                    session=session,
                    user_query=query,
                    assistant_answer=render_blocks_text(emitted),
                    analysis=analysis,
                    query_type="emergency" if final_action in {"emergency_redirect", "mental_health_crisis"} else "unknown",
                    user_id=user_id,
                )
                return

            # Use the monotonic message counter (survives the window cap) so the
            # turn cap actually fires and the interview can terminate.
            elapsed = session.total_messages
            terminal = is_terminal_turn(turn_count=elapsed, analysis=analysis)
            # Consolidate (summarise instead of asking again) once enough facts
            # have accumulated, enough exchanges have passed, or we're confident.
            consolidate = _should_consolidate(wm, analysis, self._c.settings, total_messages=elapsed)
            needs_followup = bool((analysis or {}).get("needs_followup"))
            # On a consolidate/closing turn, deliver the assessment — don't tack
            # on another question.
            allow_followups = needs_followup and not terminal and not consolidate
            response_mode = str((analysis or {}).get("response_mode") or "generative_answer")

            rewritten = (analysis or {}).get("rewritten_query")
            active_query = (
                rewritten.strip() if rewritten and rewritten.strip() and rewritten != query else query
            )

            routing_mode, query_type = decide_routing(analysis=analysis, wm=wm, raw_query=query)
            route_cfg = get_config(query_type)
            intent_str = (analysis or {}).get("intent") or "unknown"
            vector_top_k, reranker_top_k, graph_hops = _route_budget(routing_mode, route_cfg)

            retrieval_query_text = build_retrieval_query(active_query, wm)
            if vector_top_k > 0:
                retriever, namespace = self._c.vector_retriever_factory.resolve(specialty_config)
                matches = await asyncio.to_thread(
                    retriever.retrieve,
                    retrieval_query_text, vector_top_k, reranker_top_k,
                    namespace=namespace,
                )
            else:
                matches = []

            processor = EntityProcessor()
            vector_context_str, extracted_entities, _ = processor.process_matches(
                matches,
                priority_entity_types=route_cfg.priority_entity_types,
                boost_drug_pairs=route_cfg.boost_drug_pairs,
                query=retrieval_query_text,
            )

            if self._c.settings.GRAPH_RETRIEVAL_ENABLED and graph_hops > 0 and extracted_entities:
                graph_lines = await asyncio.to_thread(
                    self._c.kg_retriever.retrieve_relations, extracted_entities, graph_hops, 20,
                )
                graph_context_str = (
                    "\n".join(f"- {g}" for g in graph_lines)
                    if graph_lines else "No relevant relations found."
                )
            else:
                graph_context_str = ""

            episodic_context_str = ""
            if user_id and self._c.episodic is not None:
                episodic_context_str = await self._load_episodic_context(
                    user_id=user_id, query_text=retrieval_query_text
                )

            demo = await self._load_demographics(identity)
            authoritative = _authoritative_demographic_fields(demo)
            memory_payload = assemble_memory_payload(
                wm=wm,
                user_query=query,
                query_type=intent_str,
                goal=route_cfg.goal,
                vector_context=vector_context_str,
                graph_context=graph_context_str,
                authoritative_demographics=authoritative,
            )
            combined_memory = memory_payload.memory_context
            if episodic_context_str:
                combined_memory = episodic_context_str.strip() + "\n\n" + combined_memory

            from app.services.demographics import render_demographic_block

            demographic_context = render_demographic_block(demo, analysis, query)
            _profile = self._health_profile_block(identity, analysis, query)
            demographic_context = '\n\n'.join(
                part for part in (demographic_context, _profile) if part
            )
            system_prompt, user_prompt = _compose_answer_prompts(
                query=query,
                memory_context=combined_memory,
                conversation_history=memory_payload.conversation_context,
                vector_context=vector_context_str,
                graph_context=graph_context_str,
                query_type=intent_str,
                risk_level=str((analysis or {}).get("risk_level") or "none"),
                # A consolidate turn closes the interview like terminal: the
                # validator drops any stray follow_up so the model must deliver
                # the summary/assessment instead of asking again.
                terminal=terminal or consolidate,
                allow_followups=allow_followups,
                consolidate=consolidate,
                response_mode=response_mode,
                demographic_context=demographic_context,
                output_format="blocks",
                specialty_persona=specialty_config.persona,
            )

            token_stream = stream_openrouter_tokens(
                model=cfg.ANSWER_MODEL or DEFAULT_MODEL,
                system_instruction=system_prompt,
                user_prompt=user_prompt,
                temperature=0.2,
            )
            from graphrag.text.sanitize import sanitize_value

            async for block in aiter_blocks(token_stream, terminal=terminal or consolidate):
                # Same deterministic backstop as the prose paths, generalised
                # over a block's data shape (str / list / nested model) so a
                # new block type needs no new sanitizer code. See
                # graphrag/text/sanitize.py:sanitize_value.
                block = block.model_copy(update={"data": sanitize_value(block.data)})
                emitted.append(block)
                yield block

            # A concluded answer (gathering done + final assessment delivered)
            # flips the sticky doctor-summary flag. Emit a trailing control block
            # so the client can reveal the "Show this to your doctor" affordance.
            # It is NOT appended to `emitted` — control state never enters memory.
            if terminal or consolidate:
                session.doctor_summary_ready = True
            yield _answer_state_block(session.doctor_summary_ready)
            suggested = _extract_suggested_specialty(
                analysis,
                current_specialty=specialty_config.key,
                relevance_threshold=specialty_config.relevance_threshold,
                total_messages=elapsed,
            )
            label = derive_complaint_label(analysis)
            if label is not None:
                from graphrag.schemas.blocks import ComplaintLabelBlock, ComplaintLabelData

                # Same control-block treatment as answer_state/suggested_specialty:
                # never appended to `emitted`, so it is not persisted as a message.
                yield ComplaintLabelBlock(type="complaint_label", data=ComplaintLabelData(label=label))
            if suggested is not None:
                from graphrag.schemas.blocks import SuggestedSpecialtyBlock

                # NOT appended to `emitted`: control state, never conversation
                # content, and never persisted into memory below.
                yield SuggestedSpecialtyBlock(type="suggested_specialty", data=suggested)

            if user_id and self._c.episodic is not None:
                asyncio.create_task(self._ingest_episodic_safe(identity=identity, utterance=query))

            await save_after_turn(
                self._c.session_manager,
                session=session,
                user_query=query,
                assistant_answer=render_blocks_text(emitted),
                analysis=analysis or {},
                query_type=query_type.value,
                user_id=user_id,
            )

        except Exception as exc:
            logger.error(
                "Block stream pipeline failed (error_type=%s)",
                type(exc).__name__,
            )
            # Surface a terminal warning block so the client isn't left hanging
            # mid-stream with a silently dropped connection. Mirrors
            # RAG-pulmonology's api.py::ndjson_stream() error path (see
            # AUDIT_REPORT.md §6/§7): a `warning` block, not a bare `summary`,
            # so the client can distinguish "something failed" from a normal
            # answer and render it accordingly.
            from graphrag.schemas.blocks import WarningBlock, WarningData

            warning_text = (
                exc.message
                if isinstance(exc, AppError)
                else (
                    "Sorry — something went wrong while generating the answer. "
                    "Please try again."
                )
            )
            yield WarningBlock(
                type="warning",
                data=WarningData(
                    text=warning_text,
                    severity="info",
                ),
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _answer_async(
        self,
        *,
        query: str,
        memory_context: str,
        conversation_history: str,
        vector_context: str,
        graph_context: str,
        query_type: str,
        goal: str,
        risk_level: str = "none",
        media_context: str = "",
        media: list | None = None,
        demographic_context: str = "",
        specialty_persona: str | None = None,
    ) -> str:
        """
        Non-streaming OpenRouter answer. Reuses OpenRouterLLM's prompt assembly but
        bypasses the sync stdout-printing path. When ``media`` parts are given
        the answer call is multimodal; ``media_context`` adds extracted text.

        ``specialty_persona`` is forwarded to ``_compose_answer_prompts`` ->
        ``compose_system_prompt`` — omitted, it falls back to the original
        general-medicine identity text (see prompt_layers.layer_core_identity).
        """
        from graphrag.config.settings import settings as cfg
        from graphrag.llm.openrouter_client import DEFAULT_MODEL, generate_text_async

        system_prompt, user_prompt = _compose_answer_prompts(
            query=query,
            memory_context=memory_context,
            conversation_history=conversation_history,
            vector_context=vector_context,
            graph_context=graph_context,
            query_type=query_type,
            risk_level=risk_level,
            media_context=media_context,
            demographic_context=demographic_context,
            specialty_persona=specialty_persona,
        )
        # Vision-capable model when an image is attached; text model otherwise.
        model = (cfg.VISION_MODEL if media else cfg.ANSWER_MODEL) or DEFAULT_MODEL
        from graphrag.text.sanitize import strip_emojis

        try:
            text = await generate_text_async(
                user_prompt,
                model=model,
                system_instruction=system_prompt,
                temperature=0.2,
                media=media or None,
            )
        except AppError:
            # Preserve an existing application-level error and its safe message.
            raise
        except Exception as exc:
            logger.error(
                "LLM answer generation failed (error_type=%s)",
                type(exc).__name__,
            )
            raise UpstreamUnavailable(
                "The answer generation service is temporarily unavailable. "
                "Please try again shortly."
            ) from exc

        # Deterministic backstop: remove emojis from the generated answer.
        return strip_emojis(text) or ""

    def _health_profile_block(
        self, identity: IdentityContext, analysis, query: str
    ) -> str:
        """
        Render the relevant slice of the Backend-supplied clinical profile.

        Fails open exactly as demographics does: a missing, partial or malformed
        profile yields an empty block and the turn proceeds. Profile data is used
        for this prompt only. It is never persisted, embedded, forwarded to PMS,
        or written to episodic memory.
        """
        raw = getattr(identity, "health_profile", None)
        if not raw:
            return ""
        try:
            from app.schemas.chat import HealthProfileEnvelope
            from app.services.profile import render_health_profile_block

            profile = HealthProfileEnvelope.model_validate(raw)
            return render_health_profile_block(profile, analysis, query)
        except Exception as exc:  # noqa: BLE001 - never break a turn
            # Type name only: this path handles patient clinical data.
            logger.warning("Health profile unusable (ignored): %s", type(exc).__name__)
            return ""

    async def _load_demographics(self, identity: IdentityContext):
        """
        Build the AI-safe DemographicContextV1 for this turn (or None).

        The Backend now sends demographics ON the request. GM previously opened
        its own MongoDB connection to the Backend's `users` collection and looked
        the patient up by ObjectId — one service reading another's database,
        which broke when the Backend moved to PostgreSQL.

        Fail-open, as before: anything missing or malformed yields None so a turn
        never breaks. The single object still drives both the injected block and
        the authoritative-field suppression in session state, so the two
        demographic sources cannot conflict.
        """
        payload = getattr(identity, "demographics", None)
        if not payload:
            return None
        try:
            from app.services.demographics.types import DemographicContextV1

            ctx = DemographicContextV1(**payload)
            return None if ctx.is_empty() else ctx
        except Exception as exc:  # noqa: BLE001 — fail open
            logger.warning("Demographics build failed: %s", exc)
            return None

    async def _load_episodic_context(self, *, user_id: str, query_text: str) -> str:
        """Best-effort episodic context block; empty string on any failure."""
        try:
            from episodic.schemas.retrieval import RetrievalRequest
            block = await self._c.episodic.context_pipeline.build(
                RetrievalRequest(user_id=user_id, query_text=query_text)
            )
            return block.rendered_prompt or ""
        except Exception as exc:
            logger.warning("Episodic context load failed: %s", exc)
            return ""

    async def _ingest_episodic_safe(
        self,
        *,
        identity: IdentityContext,
        utterance: str,
        specialty_config: SpecialtyConfig | None = None,
    ) -> None:
        """
        Ingest the turn into episodic memory (existing behaviour) AND, once the
        clinical extractor has produced an episode, hand that episode to the PMS
        producer. This is THE integration point after clinical extraction — the
        producer's wired client is NullPMSClient today, so nothing is sent yet.

        ``specialty_config.source_service`` becomes the PMS event's
        ``source.service`` (provenance only, never authorization). Omitted ->
        ``ClinicalMemoryProducer``'s own default ("general-medicine"), so
        existing callers are unaffected.
        """
        try:
            result = await self._c.episodic.ingest_pipeline.run(
                user_id=identity.user_id, utterance=utterance
            )
        except Exception as exc:
            logger.warning("Episodic ingest failed: %s", exc)
            return

        # ── PMS producer: emit ClinicalMemoryEventV1 AFTER extraction ─────────
        # `result.stored` is the freshly-extracted, persisted Episode. Emitting
        # is fail-open and (today) a no-op sink, so the turn is never affected.
        episode = getattr(result, "stored", None)
        if episode is not None:
            from app.services.pms import SPECIALTY_SERVICE_DEFAULT, ClinicalMemoryProducer

            await ClinicalMemoryProducer(self._c.pms).emit_from_episode(
                identity=identity,
                episode=episode,
                source_service=(
                    specialty_config.source_service if specialty_config else SPECIALTY_SERVICE_DEFAULT
                ),
            )

    @staticmethod
    def _extract_followups(analysis: dict[str, Any] | None) -> list[str]:
        if not analysis or not analysis.get("needs_followup"):
            return []
        raw = analysis.get("followup_questions") or []
        # Hard cap: ≤1 question per turn (project contract).
        return [q for q in raw[:1] if q]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Stage:
    """Record `stage`: duration_ms in the timing dict, exception-safe."""

    def __init__(self, name: str, sink: dict[str, int]) -> None:
        self._name = name
        self._sink = sink
        self._t0 = 0.0

    def __enter__(self) -> _Stage:
        self._t0 = time.monotonic()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._sink[self._name] = int((time.monotonic() - self._t0) * 1000)


def _route_budget(mode: RoutingMode, cfg) -> tuple[int, int, int]:
    if mode == RoutingMode.NO_RETRIEVAL:
        return (0, 0, 0)
    if mode == RoutingMode.MEMORY_FIRST:
        return (3, 3, 0)
    return (cfg.vector_top_k, cfg.reranker_top_k, cfg.graph_hops)


def _authoritative_demographic_fields(demo) -> frozenset[str]:
    """
    Which demographic fields the Backend-supplied profile authoritatively owns
    this turn, among the ones the conversational session state can also carry
    (age, sex). Used to suppress conflicting conversational values from the
    session-state block. Height/weight/BMI/location are Mongo-only (the session
    state never extracts them), so they need no suppression.
    """
    if demo is None:
        return frozenset()
    fields: set[str] = set()
    if getattr(demo, "age", None) is not None:
        fields.add("age")
    if getattr(demo, "sex", None):
        fields.add("sex")
    return frozenset(fields)


# Confidence floor below which a suggestion is never surfaced to the patient.
# A low-confidence or borderline guess is worse than none: it reads as the
# assistant being unsure of its own specialty, which erodes trust faster than
# just answering the question. Kept as a module constant (not buried inline)
# so product can retune it without hunting through the extraction logic.
SUGGESTED_SPECIALTY_MIN_CONFIDENCE: float = 0.85

# A redirect suggested from the patient's very first message hasn't earned
# it: there's barely enough information yet to judge "this isn't my
# specialty" versus the gatekeeper just pattern-matching on a keyword.
# Require at least one full prior exchange (one user + one assistant
# message already saved) before a redirect can fire at all, so "do not
# redirect before enough input" is enforced in code — identically across
# every specialty — rather than left to prompt wording alone.
SUGGESTED_SPECIALTY_MIN_TOTAL_MESSAGES: int = 2

# Cap on how many extracted items compose a label ("Cough & Fever" = 2) and on
# the rendered length, so a verbose extraction still yields a short label
# rather than a wall of text Care Journey / Health Timeline weren't built to
# show.
_COMPLAINT_LABEL_MAX_ITEMS: int = 2
_COMPLAINT_LABEL_MAX_CHARS: int = 60


def _title_case_phrase(phrase: str) -> str:
    """Title-cases a noun phrase without mangling things that shouldn't be
    capitalised word-by-word in a naive way (kept simple on purpose: the
    gatekeeper already extracts short, clean noun phrases, not sentences)."""
    return " ".join(w.capitalize() for w in phrase.split())


def derive_complaint_label(analysis: dict[str, Any] | None) -> str | None:
    """
    Derive a short, standardised complaint label ("Fever", "Cough & Fever",
    "Knee Pain") from the gatekeeper's own grounded entity extraction — never
    a new generative call, and never anything the patient did not state.

    Why this is safe to call "never invented": the gatekeeper prompt's own
    ENTITY EXTRACTION section already instructs "Extract ONLY what the
    message states; never invent" for `medical_entities.symptoms` /
    `conditions` (see analyzer.py). This function only FORMATS that already-
    extracted, already-grounded list — composing a label cannot introduce a
    symptom or diagnosis the patient never reported, because it has no
    access to anything beyond what extraction already captured.

    One label per CALL, not per conversation — the caller (Core, via the
    chat response) is responsible for writing it only on the turn that
    establishes a conversation's complaint and leaving it alone afterwards,
    the same way the conversation's title is set once and never overwritten.

    Symptoms are preferred over conditions (a presenting complaint, e.g.
    "fever", is what the patient is HERE for; a condition, e.g. "asthma", is
    background history mentioned in passing and a weaker signal of why this
    conversation started). Returns None — never an empty string — when there
    is nothing grounded to build a label from, so the caller's own fallback
    (the conversation's existing title) still applies.
    """
    if not isinstance(analysis, dict) or not analysis or "error" in analysis:
        return None
    entities = analysis.get("medical_entities")
    if not isinstance(entities, dict):
        return None

    symptoms = entities.get("symptoms")
    conditions = entities.get("conditions")
    candidates = symptoms if isinstance(symptoms, list) and symptoms else conditions
    if not isinstance(candidates, list):
        return None

    # A genuine "concise noun phrase" (what the extraction prompt asks for)
    # is short: "fever", "sore throat", "knee pain". If the gatekeeper ever
    # misbehaves and a whole sentence lands in `symptoms` instead, that is
    # not a usable label candidate — degrading to None (the caller's own
    # title-based fallback) beats truncating a sentence mid-word into
    # something that reads as broken rather than standardised.
    phrases = [
        c.strip() for c in candidates
        if isinstance(c, str) and c.strip()
        and len(c.strip()) <= 30 and len(c.strip().split()) <= 4
    ]
    if not phrases:
        return None

    label = " & ".join(_title_case_phrase(p) for p in phrases[:_COMPLAINT_LABEL_MAX_ITEMS])
    if len(label) > _COMPLAINT_LABEL_MAX_CHARS:
        # Two short phrases can still combine past the cap; fall back to the
        # single highest-signal item rather than a cut-off joined string.
        label = _title_case_phrase(phrases[0])
    return label or None




def _extract_suggested_specialty(
    analysis: dict[str, Any] | None,
    *,
    current_specialty: str,
    relevance_threshold: int = 0,
    total_messages: int = 0,
) -> "SuggestedSpecialtyData | None":
    """
    Validate the gatekeeper's raw ``suggested_specialty`` claim and return a
    typed, trustworthy value — or ``None`` if there is nothing worth showing.

    The gatekeeper prompt (per specialty, see app/specialty/content/) may emit
    an OPTIONAL ``suggested_specialty`` object alongside its usual JSON
    analysis when the query looks like it belongs to a different specialty.
    That raw claim is UNTRUSTED model output and is never forwarded as-is:
    this function is the one place that decides whether it is fit to reach a
    client, by checking every field the product contract requires:

        * slug must be a real, OTHER specialty (never the specialty that is
          already answering — redirecting a patient to the specialty they are
          already in is meaningless and signals a confused gatekeeper).
        * confidence must be a real number in [0, 1], and must clear
          SUGGESTED_SPECIALTY_MIN_CONFIDENCE — the threshold lives here, not
          in the prompt, so it can be retuned without touching any specialty's
          clinical prompt text.
        * the gatekeeper's OWN stated relevance score for the CURRENT
          specialty (``analysis[f"{current_specialty}_relevance"]``) must
          actually be below ``relevance_threshold``. This is the fix for
          "inconsistent / premature" redirects: every specialty's prompt
          asks the model to self-report "only suggest when YOUR OWN
          relevance is low", but that was previously enforced by prompt
          wording alone — nothing stopped a model from setting a high
          confidence suggested_specialty on a turn it ALSO scored as highly
          relevant to its own specialty, an internally contradictory claim.
          Enforcing the cross-check here, in code, makes the gate consistent
          across every specialty regardless of how any one prompt is worded,
          and FAILS CLOSED (rejects the suggestion) when the own-relevance
          score is missing or unreadable — an unverifiable claim is treated
          as an unjustified one, never as a free pass.
        * reason_code / display_message are optional free text, truncated to
          a sane length so a verbose model can't balloon the payload.
        * ``total_messages`` (the session's running message count, same
          counter ``_should_consolidate``'s turn-count backstop uses) must
          be at least ``SUGGESTED_SPECIALTY_MIN_TOTAL_MESSAGES`` — never
          redirect on the patient's opening message, before there has been
          even one full prior exchange to judge relevance from.

    Any structural problem — missing key, wrong type, out-of-range value,
    `analysis` itself being None/empty/an error dict — yields None rather than
    raising. A malformed suggestion must degrade to "no suggestion", exactly
    like every other optional signal on this path (followups, demographics).
    """
    if not analysis or "error" in analysis:
        return None
    if total_messages < SUGGESTED_SPECIALTY_MIN_TOTAL_MESSAGES:
        return None
    raw = analysis.get("suggested_specialty")
    if not isinstance(raw, dict):
        return None

    slug = raw.get("slug")
    if not isinstance(slug, str) or not slug.strip():
        return None
    slug = slug.strip().lower().replace("-", "_")

    from app.specialty.registry import SPECIALTY_KEYS

    if slug not in SPECIALTY_KEYS or slug == current_specialty:
        return None

    # Deterministic cross-check: the gatekeeper's own relevance score for
    # ITS OWN specialty must actually be below threshold. A model claiming
    # both "I am highly relevant" and "redirect elsewhere" in the same turn
    # is self-contradictory, and that contradiction is exactly what made
    # redirects feel premature/inconsistent before this check existed.
    own_relevance = analysis.get(f"{current_specialty}_relevance")
    if isinstance(own_relevance, bool) or not isinstance(own_relevance, (int, float)):
        return None
    if float(own_relevance) >= relevance_threshold:
        return None

    confidence = raw.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None
    confidence = float(confidence)
    if not (0.0 <= confidence <= 1.0) or confidence < SUGGESTED_SPECIALTY_MIN_CONFIDENCE:
        return None

    reason_code = raw.get("reason_code")
    reason_code = reason_code.strip()[:60] if isinstance(reason_code, str) else ""
    display_message = raw.get("display_message")
    display_message = display_message.strip()[:200] if isinstance(display_message, str) else ""

    from graphrag.schemas.blocks import SuggestedSpecialtyData

    try:
        return SuggestedSpecialtyData(
            slug=slug,
            confidence=confidence,
            reason_code=reason_code,
            display_message=display_message,
        )
    except Exception:  # noqa: BLE001 - never break the turn over an optional signal
        return None


def _answer_state_block(show_doctor_summary: bool) -> Block:
    """Build the trailing control block carrying per-turn answer state."""
    from graphrag.schemas.blocks import AnswerStateBlock, AnswerStateData

    return AnswerStateBlock(
        type="answer_state",
        data=AnswerStateData(show_doctor_summary=show_doctor_summary),
    )


def _canned_message(final_action: str) -> str:
    if final_action == "refuse":
        return (
            "I’m designed to assist only with healthcare-related questions. "
            "Please ask a medical or health-related question so I can help."
        )
    if final_action == "mental_health_crisis":
        return (
            "I’m really glad you told me this, and I’m sorry you’re carrying so "
            "much right now. What you’re feeling is real and you don’t have to "
            "face it alone. If you might act on these thoughts or feel unsafe, "
            "please call 112 or go to the nearest emergency room now. To talk to "
            "someone right away, India’s free 24/7 Tele-MANAS line is 14416 "
            "(or 1-800-891-4416), and KIRAN is 1800-599-0019; outside India, "
            "contact your local crisis line. If you can, reach out to someone "
            "you trust and stay with them. Asking for help is a strong first step."
        )
    return (
        "**Medical Emergency:** Your symptoms may indicate a serious or "
        "life-threatening condition. Please call 112 immediately or go to the "
        "nearest emergency room or hospital as soon as possible."
    )


def _should_consolidate(
    wm, analysis: dict[str, Any] | None, settings, total_messages: int = 0
) -> bool:
    """
    Whether this triage turn should stop gathering and consolidate a summary.

    True once enough distinct clinical facts have accumulated
    (``CONSOLIDATE_MIN_FACTS``), the consultation has run enough exchanges
    (``CONSOLIDATE_AFTER_TURNS`` — a backstop for cases the weak extractor
    under-counts), or the gatekeeper is already confident. Keeps summaries as
    checkpoints, and guarantees the interview can't collect info forever.
    """
    from graphrag.domain.messages import parse_diagnostic_confidence
    from Memory_Layer.session_memory import count_clinical_facts

    if count_clinical_facts(wm.state) >= settings.CONSOLIDATE_MIN_FACTS:
        return True
    if total_messages // 2 >= settings.CONSOLIDATE_AFTER_TURNS:
        return True
    confidence = parse_diagnostic_confidence((analysis or {}).get("diagnostic_confidence"))
    return confidence is not None and confidence >= settings.DIAGNOSTIC_CONFIDENCE_THRESHOLD


def _compose_answer_prompts(
    *,
    query: str,
    memory_context: str,
    conversation_history: str,
    vector_context: str,
    graph_context: str,
    query_type: str,
    risk_level: str = "none",
    terminal: bool = False,
    allow_followups: bool = True,
    output_format: str = "prose",
    consolidate: bool = False,
    response_mode: str = "generative_answer",
    media_context: str = "",
    demographic_context: str = "",
    specialty_persona: str | None = None,
) -> tuple[str, str]:
    """
    Compose the (system, user) prompt pair for the answer LLM.

    System prompt is built via the layered composer in
    [app.services.orchestration.prompt_layers]; CLI and FastAPI now share
    this single source of truth. The `has_name` flag is inferred from the
    rendered memory block — `_state_lines` writes a `Patient name:` line
    when `state.demographics["name"]` is populated. `output_format` selects
    prose (default — /chat + /chat/stream) vs NDJSON blocks (/chat/blocks).
    ``media_context`` (optional) carries a caption / extracted document text for
    an uploaded image and is injected as its own block when present.
    ``specialty_persona`` (optional) is the resolved specialty's identity text
    — forwarded to ``compose_system_prompt``; omitted, the default
    general-medicine persona is used (unchanged pre-unification behavior).
    """
    from app.services.orchestration.prompt_layers import compose_system_prompt

    has_name = "Patient name:" in memory_context
    system_prompt = compose_system_prompt(
        query_type=query_type,
        risk_level=risk_level,
        has_name=has_name,
        terminal=terminal,
        allow_followups=allow_followups,
        consolidate=consolidate,
        response_mode=response_mode,
        output_format=output_format,
        specialty_persona=specialty_persona,
    )

    media_block = f"\n=== UPLOADED FILE ===\n{media_context}\n" if media_context else ""
    # Authoritative current patient facts (Backend-supplied) — kept SEPARATE from
    # session/episodic memory and only present when relevant to this query.
    demo_block = f"\n{demographic_context}\n" if demographic_context else ""

    user_prompt = f"""
USER QUESTION: {query}
{media_block}{demo_block}
=== STRUCTURED CLINICAL MEMORY ===
{memory_context}

=== RECENT CONVERSATION ===
{conversation_history}

=== RETRIEVED MEDICAL CONTEXT ===
{vector_context}

=== GRAPH RELATIONS ===
{graph_context}
"""
    return system_prompt, user_prompt
