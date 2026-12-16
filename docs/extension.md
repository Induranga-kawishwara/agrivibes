# AgriVibe Extension Design Note

## Overview & Architecture

AgriVibe has been extended across all seven specification cases while preserving the baseline orchestrator-specialist architecture, guardrails, and evaluation gate.

```mermaid
flowchart TB
    F([Farmer]) -->|question| UI[Gradio frontend :7860]
    UI -->|HTTP /chat| LANG[Language Layer: detect si/en + glossary]
    LANG --> GUARD[Guardrails: PromptInjection + Moderation + PII Phone/NIC]
    GUARD --> ASK[Ask First Gate: slot check, max 2 questions]
    ASK -->|needs_clarification| UI
    ASK -->|ok| ORC[Orchestrator Agent]
    ORC <--> MEM[(Postgres / InMemory Store & Checkpointer)]
    ORC -->|ask_weather_agent + timeout/cache| WX[Weather Agent]
    ORC -->|ask_farm_context_agent + timeout/cache| FC[Farm Context Agent]
    ORC -->|ask_knowledge_agent + timeout/cache| KN[FieldOracle + Passage Fence]
    ORC -->|ask_market_agent + timeout/cache| MK[Market Agent]
    ORC -->|ask_advisory_agent| ADV[Advisory Agent + DoseRangeCheck]
    WX -->|MCP| FS[FieldSat MCP :8001]
    FC -->|MCP| FS
    MK -->|MCP| MKMCP[MarketMCP :8002]
    KN -->|current/old filter + rerank| PC[(Pinecone)]
```

## Case Summaries, Trade-offs & Limitations

### Case 1: The Fifth Specialist (`market-mcp` + Market Agent)
- **Where it plugs in**: `market-mcp/` FastMCP server on port `8002` (`get_paddy_prices`, `get_guaranteed_price` over a 12-row synthetic dataset labelled `MADE_UP_SYNTHETIC_DATA`); `backend/src/agrivibe/agents/market/` + `ask_market_agent` in `orchestrator/tools.py`.
- **Alternatives & trade-offs**: Loading `market-mcp` with `required=False` lets AgriVibe start and answer non-market questions even if `market-mcp` is down, recording `missing: ["market"]` instead of crashing startup.
- **Known limitation**: Prices are synthetic and cover only `Bg 352` and `Bg 300` over 6 weeks.

### Case 2: Slow and Broken Tools
- **Where it plugs in**: `SPECIALIST_TIMEOUT_S` (`asyncio.wait_for` in `orchestrator/tools.py`), `missing` list on `AgriVibeState` and `ChatResponse`, and `ToolCacheMiddleware` (`TTLCache` in `core/cache.py` keyed by tool name + canonical args, `TOOL_CACHE_TTL_S`). Failed calls are never cached; transient errors retry once.
- **Trade-off**: In-memory `TTLCache` is single-process (matching AgriVibe's single-worker model) rather than Redis, avoiding extra infrastructure.
- **Known limitation**: Cache is lost on backend restart.

### Case 3: Safety Net
- **Where it plugs in**: `PromptInjectionGuard` in `core/guardrails.py` + `ChatService.chat`, `NIC_PATTERN` (`9 digits + V/X` or `12 digits`) in `PIIMiddleware` + `redact_pii` (answers, logs, Langfuse mask), and `ToolOutputFence` applied to FieldOracle `search_knowledge` passages. Poisoned test PDFs live in `backend/corpus_attack/`.
- **Uncaught attack (documented)**: Base64-encoded, multi-turn split, or Sinhala-obfuscated instruction overrides (e.g., splitting `"ignore previous instructions"` across two turns or encoding it in Base64) bypass deterministic regex checks.

### Case 4: Memory with Manners
- **Where it plugs in**: `db/memory_store.py` (`PostgresStore` + `PostgresSaver` when `DATABASE_URL` is set, `InMemoryStore`/`InMemorySaver` fallback), `save_requirements` (explicit `variety` and `sowing_date` only, change detection), `get_my_memory` / `forget_my_memory` tools, and `DELETE /memory/{user_id}` (`api/memory.py`).
- **Trade-off**: LangGraph's native `PostgresStore` keeps memory and checkpoints in one Postgres service (`compose.yaml`) rather than adding a separate Mem0 service.
- **Known limitation**: No authentication middleware on `DELETE /memory/{user_id}` in this demo mode.

### Case 5: Ask First
- **Where it plugs in**: `agents/orchestrator/clarification.py` (`REQUIRED_SLOTS` per question type) invoked in `ChatService.chat` before any specialist runs, returning `status: "needs_clarification"` with `thread_id`, skipping field questions when saved in store, and capping at `MAX_CLARIFICATIONS` (2).
- **Known limitation**: Pending clarification state in `ChatService._pending` is in-memory per thread; a backend restart mid-clarification resets the counter.

### Case 6: Old and New Documents
- **Where it plugs in**: `POST /documents` (`status: current|old`, `effective_from`), `KnowledgeService.index_pdf` (deterministic `doc_id` + chunk IDs prevent duplicates), `search_chunks` (`status == "current"` default, `include_old=True` for past queries), and `format_passages` citing `doc_id` and `effective_from`. Three synthetic old PDFs live in `backend/corpus_extra/`.
- **Known limitation**: Past-intent detection uses deterministic regex markers (`2020-2025`, `old`, `previous`, `last year`).

### Case 7: Language Layer
- **Where it plugs in**: `core/language.py` (`detect_language` for Sinhala `si` vs `en`, `LanguageLayer` using `backend/data/glossary_si.json` with 12 farm terms, and `verify_numbers_and_field_ids` fallback to English if any number or `SL-PADDY-*` ID is dropped).
- **Known limitation**: Singlish detection relies on a curated vocabulary set; very short ambiguous Singlish messages default to `en`.
