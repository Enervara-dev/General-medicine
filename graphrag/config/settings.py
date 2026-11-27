"""
Typed configuration for the Enervera Medical GraphRAG system.

All environment variables are declared in `Settings` (a `pydantic-settings`
model). Required vars default to `None` so importing this module never fails;
callers must invoke `settings.validate_required(mode)` at startup to fail fast
with a clear error listing every missing variable.

Backward compatibility:
    The legacy `Config` class is preserved as a thin facade so existing code
    paths (`from graphrag.config.settings import Config`) keep working. New
    code should `from graphrag.config.settings import settings`.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load `.env` once at import so legacy modules that read `os.getenv` directly
# (e.g. clean_chunks.py, check_api.py) still see the values. pydantic-settings
# also reads the file; the double load is a no-op for existing env vars.
load_dotenv()


Mode = Literal["api", "cli", "ingest"]


class ConfigError(RuntimeError):
    """Raised when required configuration is missing for the requested mode."""


class Settings(BaseSettings):
    """Typed environment configuration loaded from `.env` or the process env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ----- HTTP service (FastAPI on Render) -----
    PORT: int = 8000
    LOG_LEVEL: str = "INFO"
    # Optional API key for the /chat and /episodic routes. If unset, those
    # routes are open. If set, every request must send X-API-Key matching.
    API_KEY: str | None = None
    # Comma-separated list of allowed CORS origins for the frontend. Use "*"
    # to allow any origin (fine while the service is gated by API_KEY, but
    # tighten this for production once the real frontend URL is known).
    # Example: "https://app.enervera.com,https://staging.enervera.com"
    CORS_ORIGINS: str = "*"
    # When true, /chat includes the internal gatekeeper `analysis` block
    # (intent, risk_level, medical_entities, rewritten_query, final_action) in
    # the JSON response. Default false so production never exposes the query
    # analyser's internals; enable only for local debugging.
    EXPOSE_DIAGNOSTICS: bool = False

    # ----- Pinecone (vector index) -----
    PINECONE_API_KEY: str | None = None
    PINECONE_INDEX_NAME: str = "enervera"

    # ----- Pinecone: separate per-account config for the unified specialty
    # retrieval resolver (graphrag/retrieval/pinecone_accounts.py). NOT used
    # by the live AsyncOrchestrator pipeline, which is unchanged and still
    # reads PINECONE_API_KEY/PINECONE_INDEX_NAME above directly — these exist
    # so a specialty's Pinecone account/index/namespace can be resolved
    # config-driven for validation/tooling, per SPECIALTY_PARITY_REPORT.md.
    #
    # GM's own account. Falls back to PINECONE_API_KEY/PINECONE_INDEX_NAME
    # above when unset, so an env with only the legacy vars still resolves.
    GM_PINECONE_API_KEY: str | None = None
    GM_PINECONE_INDEX: str | None = None
    # Pinecone's actual unnamed/default namespace key is "" (empty string),
    # confirmed live via describe_index_stats. Ops conventionally write the
    # placeholder "__default__" in .env for readability; the resolver
    # translates that placeholder to "" rather than querying a namespace
    # literally named "__default__" (which does not exist and would return
    # zero results). Any other value is used as a literal namespace.
    GM_PINECONE_NAMESPACE: str | None = None

    # The 6-specialty shared account. SPECIALIST_PINECONE_API_KEY/INDEX are
    # the names this field set was DESIGNED around; the actual value seen in
    # at least one deployed .env instead reuses the legacy, unprefixed
    # PINECONE_API_KEY / a new PINECONE_INDEX var for this purpose (see
    # SPECIALTY_PARITY_REPORT.md). The resolver prefers the SPECIALIST_-
    # prefixed vars and falls back to PINECONE_API_KEY / PINECONE_INDEX so it
    # works with either naming without requiring an env rewrite.
    SPECIALIST_PINECONE_API_KEY: str | None = None
    SPECIALIST_PINECONE_INDEX: str | None = None
    # Legacy/alternate name actually observed in use for the specialist
    # account's index (NOT the same field as PINECONE_INDEX_NAME above,
    # which is GM's).
    PINECONE_INDEX: str | None = None

    # ----- Neo4j (knowledge graph) -----
    NEO4J_URI: str = "bolt://127.0.0.1:7687"
    NEO4J_USERNAME: str = "neo4j"
    NEO4J_PASSWORD: str | None = None
    # Master switch for the Stage-3 graph-traversal step. Currently OFF: the
    # Neo4j Aura instance is unreachable and graph relations add latency + noise
    # without value. Flip to true (or set env GRAPH_RETRIEVAL_ENABLED=true) to
    # re-enable once the graph is back.
    GRAPH_RETRIEVAL_ENABLED: bool = False

    # ----- OpenRouter (LLM provider) -----
    OPENROUTER_API_KEY: str | None = None
    OPENROUTER_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0, le=600)
    OPENROUTER_MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    OPENROUTER_RETRY_BASE_SECONDS: float = Field(default=1.0, gt=0, le=30)

    # All models are accessed through OpenRouter.
    # Override individual roles through their environment variables.
    ANSWER_MODEL: str = "openai/gpt-4o"
    EXTRACTION_MODEL: str = "openai/gpt-4o"
    CLEANING_MODEL: str = "openai/gpt-4o"
    CLASSIFIER_MODEL: str = "openai/gpt-4o"
    QUERY_ANALYZER_MODEL: str = "openai/gpt-4o"
    QUERY_ANALYZER_FALLBACK_MODEL: str = "google/gemini-2.5-flash-lite"
    SUMMARIZATION_MODEL: str = "openai/gpt-4o"

    # ----- Media / image upload (multimodal input) -----
    # Master switch for the /chat/image endpoint. When false the route returns
    # 503 so the text-only service is unaffected.
    MEDIA_UPLOAD_ENABLED: bool = True
    # Hard ceiling on a single uploaded file (bytes). Default 10 MB.
    MEDIA_MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
    # Comma-separated allow-list of accepted MIME types. PNG + JPEG to start;
    # add "application/pdf" etc. here as processors gain support.
    MEDIA_ALLOWED_MIME_TYPES: str = "image/png,image/jpeg"
    # Where uploaded bytes are persisted by the default LocalMediaStorage.
    # Swap the storage backend (S3/GCS) without touching this path.
    MEDIA_STORAGE_DIR: str = "data/uploads"
    # Multimodal-capable model for image classification + understanding.
    # Defaults to GPT-4o for multimodal understanding; override per env.
    VISION_MODEL: str = "openai/gpt-4o"

    # Legacy — kept readable for backward compat but no longer required.
    OPEN_ROUTER_KEY: str | None = None

    # Confidence-based stopping. The gatekeeper estimates a 0–100 confidence in
    # the leading diagnosis each turn (``diagnostic_confidence``). Once it reaches
    # this threshold the turn is treated as "terminal": the model stops asking
    # follow-up questions, delivers its assessment, and the validator drops any
    # follow_up_questions block. This replaces the old fixed-turn questioning
    # pattern as the PRIMARY stop signal.
    DIAGNOSTIC_CONFIDENCE_THRESHOLD: int = 80

    # Diagnostic turn cap. A hard backstop so a low-confidence conversation can't
    # interview forever: once a session reaches this many turns the answer is
    # forced "terminal" even if confidence never crossed the threshold.
    MAX_DIAGNOSTIC_TURNS: int = 8

    # Consolidation trigger. During a triage interview each turn is just the next
    # question (no per-turn summary). Once this many distinct clinical facts have
    # accumulated (symptom / duration / severity / medication / condition), the
    # turn "consolidates": the model emits a synthesised summary + assessment
    # instead of another bare question. Keeps summaries as checkpoints, not
    # turn-by-turn narration.
    #
    # Now that extraction is LLM-based (the analyzer reliably captures symptom +
    # duration + severity + medication as distinct slots), 3 distinct facts is a
    # solid "enough to consolidate" bar. Confidence and the turn backstop below
    # still trigger consolidation for single-slot cases (e.g. a wound).
    CONSOLIDATE_MIN_FACTS: int = 3

    # Turn-based consolidation backstop (in completed exchanges). The fact count
    # above under-fires when everything lands in one slot (e.g. a wound = all
    # "symptoms"), so after this many exchanges the assistant consolidates a
    # summary regardless — it must never keep asking indefinitely.
    CONSOLIDATE_AFTER_TURNS: int = 3

    # ----- Redis (session memory; optional — falls back to in-memory) -----
    REDIS_URL: str = "redis://localhost:6379/0"
    SESSION_TTL_SEC: int = 7200

    # ----- Patient demographics -----
    # Demographics are supplied BY the Backend on each request, inside the
    # identity envelope, and are used only to build the AI-safe context block.
    #
    # There is no configuration here any more. This service previously held its
    # own MongoDB connection to the Backend's `enervara.users` collection and
    # looked the patient up by ObjectId — one service reading another's
    # database, which broke when the Backend migrated to PostgreSQL. The
    # MONGO_URI / MONGO_DB / MONGO_USERS_COLLECTION / MONGO_TIMEOUT_MS /
    # DEMOGRAPHICS_ENABLED settings that configured it are removed: nothing
    # reads them, and leaving them would suggest a connection that no longer
    # exists. Behaviour is unchanged and still fails open — a request without
    # demographics simply gets no demographic block.

    # ----- PMS (Patient Memory Service) — shadow producer, OFF by default -----
    # Master rollout flag. FALSE (production default) → NullPMSClient: no HTTP,
    # no latency, no behaviour change. TRUE → HttpPMSClient in fire-and-forget
    # SHADOW mode (chat never waits for PMS; PMS failures never affect users).
    ENABLE_PMS_SHADOW: bool = False
    # Identity-v1 rollout signal. Inbound parsing ALWAYS accepts both the legacy
    # (user_id/session_id) and new (identity envelope) formats regardless; this
    # flag only controls whether the new envelope is preferred at resolution.
    ENABLE_IDENTITY_V1: bool = True
    # PMS connection (only used when ENABLE_PMS_SHADOW=true; unset → NullPMSClient).
    # PMS_BASE_URL is the internal ALB URL, read from config — never hardcoded.
    PMS_BASE_URL: str | None = None
    PMS_INGEST_PATH: str = "/v1/memory/events"
    # ----- PMS transport ------------------------------------------------
    # "direct"  — CURRENT. GM reaches the PMS internal ALB over private VPC
    #             networking. Plain HTTPS, no SigV4, no Lattice dependency.
    #             This is the only path that exists in ap-south-1 today.
    # "lattice" — FUTURE. SigV4-signed via VPC Lattice (AWS_IAM); the
    #             implementation below is preserved unchanged for it.
    # The user assertion, canonical event, idempotency, retry, and TLS rules are
    # identical in both modes — only the transport credential differs.
    PMS_TRANSPORT: str = "direct"
    # Sent on every PMS request in both modes.
    PMS_IDENTITY_CONTRACT_VERSION: str = "1.0"

    # ----- PMS transport auth: AWS SigV4 over VPC Lattice (AWS_IAM) -----
    # GM signs each request with its ECS task-role credentials, resolved via the
    # standard AWS provider chain. Lattice verifies the signature and derives the
    # consumer identity from the authenticated principal. There is no shared
    # secret and no bearer token: the legacy PMS_SERVICE_JWT path is gone.
    PMS_SIGV4_ENABLED: bool = True
    PMS_SIGV4_SERVICE: str = "vpc-lattice-svcs"
    PMS_SIGV4_REGION: str = "ap-south-1"
    # Upper bound (seconds) applied to a 429 `Retry-After`. This runs on a
    # background task, so a large server-suggested delay is clamped rather than
    # holding the slot open.
    PMS_MAX_RETRY_AFTER_S: float = 5.0
    # Separate connect + read timeouts (short — this is a background call).
    PMS_CONNECT_TIMEOUT_MS: int = 1000
    PMS_READ_TIMEOUT_MS: int = 1500
    PMS_MAX_RETRIES: int = 1          # bounded retry on transient (timeout/5xx/429) only
    PMS_CONSUMER_ID: str = "general-medicine"   # GM's identity toward PMS
    # Legacy single-timeout knob — kept for back-compat; connect/read above win.
    PMS_TIMEOUT_MS: int = 1500

    # ----- PostgreSQL (longitudinal memory; required for new memory/ subsystem) -----
    DATABASE_URL: str | None = None
    MEMORY_CACHE_TTL_SEC: int = 300

    # ----- Episodic memory (Pinecone-backed, isolated from longitudinal) -----
    # Master switch for wiring the episodic layer into the main pipeline.
    # When false, the layer + its FastAPI app still work standalone, but the
    # CLI pipeline does not call it. Activated automatically when --user-id
    # is passed on the CLI.
    EPISODIC_MEMORY_ENABLED: bool = True
    PINECONE_EPISODIC_INDEX_NAME: str = "episodicmemory"
    EPISODIC_EXTRACTION_MODEL: str = "openai/gpt-4o"
    EPISODIC_CLARIFICATION_MODEL: str = "openai/gpt-4o"
    EPISODIC_CONTRADICTION_MODEL: str = "openai/gpt-4o"
    EPISODIC_COMPRESSION_MODEL: str = "openai/gpt-4o"
    EPISODIC_DEFAULT_TOP_K: int = 20      # how many to pull from Pinecone before rerank
    EPISODIC_DEFAULT_RETURN_K: int = 5    # how many to return after rerank + compression
    EPISODIC_DECAY_HALF_LIFE_DAYS: int = 14
    EPISODIC_MAX_CLARIFICATIONS_PER_TURN: int = 1  # contract — never exceed
    # Off-line ranking evaluation: when true, the retriever logs every query +
    # its ranked results to data/eval/retrieval_log.jsonl. Used by
    # `python -m episodic.eval.cli` for labeling and precision@k.
    EPISODIC_EVAL_LOGGING_ENABLED: bool = False
    EPISODIC_EVAL_LOG_PATH: str = "data/eval/retrieval_log.jsonl"
    EPISODIC_EVAL_LABELS_PATH: str = "data/eval/labels.jsonl"

    # Per-mode required-field sets. Add new modes here as needed.
    #
    # NEO4J_PASSWORD is deliberately NOT listed here: Neo4j is gated entirely by
    # GRAPH_RETRIEVAL_ENABLED (default false — see that field's docstring and
    # AUDIT_REPORT.md §4/§10). Requiring Neo4j credentials unconditionally would
    # fail startup even when the graph step is switched off, which is exactly
    # the behavior this unification removes. See validate_required() below,
    # which adds NEO4J_PASSWORD back to the requirement ONLY when the flag is on.
    _REQUIRED_BY_MODE: ClassVar[dict[Mode, tuple[str, ...]]] = {
        "cli": ("PINECONE_API_KEY", "OPENROUTER_API_KEY"),
        "api": ("PINECONE_API_KEY", "OPENROUTER_API_KEY"),
        "ingest": ("PINECONE_API_KEY", "OPENROUTER_API_KEY"),
    }

    def validate_required(self, mode: Mode) -> None:
        """Raise ConfigError if any env var required for `mode` is unset."""
        required = self._REQUIRED_BY_MODE.get(mode)
        if required is None:
            raise ConfigError(
                f"Unknown mode '{mode}'. Expected one of: "
                f"{sorted(self._REQUIRED_BY_MODE)}"
            )
        if self.GRAPH_RETRIEVAL_ENABLED:
            required = (*required, "NEO4J_PASSWORD")
        missing = [name for name in required if not getattr(self, name)]
        if missing:
            raise ConfigError(
                f"Missing required environment variables for mode '{mode}': "
                + ", ".join(missing)
                + ". Set them in your .env (see .env.example) or process environment."
            )


# Module-level singleton — safe to import even when env is empty.
settings = Settings()


class Config:
    """
    Legacy facade preserved for backward compatibility.

    Prefer `from graphrag.config.settings import settings` in new code.
    Attribute names are intentionally kept to match the original Config class
    (note: NEO4J_USER aliases NEO4J_USERNAME, NEO4J_PWD aliases NEO4J_PASSWORD).
    """

    PINECONE_API_KEY = settings.PINECONE_API_KEY
    PINECONE_INDEX_NAME = settings.PINECONE_INDEX_NAME
    NEO4J_URI = settings.NEO4J_URI
    NEO4J_USER = settings.NEO4J_USERNAME
    NEO4J_PWD = settings.NEO4J_PASSWORD

    OPENROUTER_API_KEY = settings.OPENROUTER_API_KEY
    OPEN_ROUTER_KEY = settings.OPEN_ROUTER_KEY  # legacy


__all__ = ["Settings", "Config", "ConfigError", "Mode", "settings"]
