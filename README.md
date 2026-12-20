# AgriVibe: multi-agent paddy advisory for Sri Lankan farmers

A farmer asks a question in plain language. An orchestrator works out what they need, consults the
specialist agents the question requires, and returns one cautious, cited answer.

This fork extends the AgriVibe baseline with all seven extension cases:

| # | Case | What was added | Where |
|---|---|---|---|
| 1 | The Fifth Specialist | MarketMCP server (made-up prices) and a Market Agent | `market-mcp/`, `backend/src/agrivibe/agents/market/` |
| 2 | Slow and Broken Tools | Time limit per specialist, `missing` in `/chat`, cache for read-only tools | `agents/orchestrator/tools.py`, `core/cache.py` |
| 3 | Safety Net | Prompt-injection check, NIC redaction, fence on FieldOracle passages | `core/guardrails.py`, `corpus_attack/` |
| 4 | Memory with Manners | Postgres-backed memory that survives restarts, updates and `DELETE /memory/{user_id}` | `db/memory_store.py`, `api/memory.py` |
| 5 | Ask First | `status: "needs_clarification"` with one short question | `agents/orchestrator/clarification.py` |
| 6 | Old and New Documents | `status` and `effective_from` on documents, current-first search | `db/vectorstore.py`, `corpus_extra/` |
| 7 | Language Layer | Sinhala in and out, glossary, number check | `core/language.py`, `data/glossary_si.json` |

Paths without a folder are under `backend/src/agrivibe/`. Design: [docs/extension.md](docs/extension.md).
Evidence: [docs/evaluation.md](docs/evaluation.md). Deployment: [docs/deployment.md](docs/deployment.md).

## Architecture

```mermaid
flowchart TB
    F([Farmer]) -->|question| UI[Gradio frontend :7860<br/>the only public port]
    UI -->|HTTP /chat| CS[ChatService]
    subgraph backend [backend :8000]
        CS --> LANG[Language Layer<br/>detect si/en, translate]
        LANG --> INJ[Prompt-injection check]
        INJ --> ASK{Ask First<br/>detail missing?}
        ASK -->|yes: needs_clarification| UI
        ASK -->|no| ORC[Orchestrator agent<br/>moderation, PII redaction, call limits]
        ORC -->|ask_weather_agent| WX[Weather Agent]
        ORC -->|ask_farm_context_agent| FC[Farm Context Agent]
        ORC -->|ask_knowledge_agent| KN[FieldOracle<br/>passage fence]
        ORC -->|ask_market_agent| MK[Market Agent]
        ORC -->|ask_advisory_agent| ADV[Advisory Agent<br/>dose check]
    end
    ORC <--> PG[(Postgres<br/>farmer memory, conversations)]
    WX & FC -->|MCP, time limit, cache| FS[FieldSat MCP :8001]
    MK -->|MCP, time limit, cache| MM[MarketMCP :8002<br/>made-up prices]
    KN -->|current docs first, rerank| PC[(Pinecone)]
    FS --> OM[Open-Meteo] & COP[Copernicus Sentinel-2]
    backend -.->|one trace per turn| LF[Langfuse]
```

Every agent call goes through the orchestrator. The frontend talks to the backend over HTTP only.
The backend talks to FieldSat and MarketMCP over MCP only.

## Setup

You need Docker with Compose v2, and keys for OpenAI, Pinecone, Copernicus Data Space and Langfuse.

```bash
cp .env.example .env     # then fill in the keys
docker compose up -d --build
```

Open <http://localhost:7860>. Then index the documents (current PDFs, and the old copies for Case 6):

```bash
docker compose cp backend/samples backend:/tmp/samples
docker compose cp backend/corpus_extra backend:/tmp/corpus_extra
docker compose cp backend/scripts/index_documents.py backend:/tmp/index_documents.py
docker compose exec backend python /tmp/index_documents.py /tmp/samples /tmp/corpus_extra
```

To work on one service without Docker, see each folder's README. Run `uv sync` in that folder and
start it with `uv run`.

## Environment variables

Required: `OPENAI_API_KEY`, `PINECONE_API_KEY`, `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET`,
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`. The baseline's other settings are listed in
`backend/.env.example`. The extension adds these:

| Variable | Default | Case | What it does |
|---|---|---|---|
| `MARKET_MCP_URL` | `http://127.0.0.1:8002/mcp` | 1 | MarketMCP server. Compose sets it to the `market-mcp` service |
| `SPECIALIST_TIMEOUT_S` | `30` | 2 | Seconds one specialist may take before AgriVibe carries on without it. Must be > 0 |
| `TOOL_CACHE_TTL_S` | `300` | 2 | Seconds a read-only tool result is reused. `0` turns the cache off. Must be >= 0 |
| `DATABASE_URL` | unset | 4 | Postgres for farmer memory and conversations. Unset: in memory, lost on restart. Compose sets it |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | `agrivibe`, `change-me`, `agrivibe` | 4 | The Compose Postgres service, and the `DATABASE_URL` built from them |
| `MAX_CLARIFICATIONS` | `2` | 5 | Clarifying questions in a row before AgriVibe answers anyway. 0 to 5 |
| `GLOSSARY_PATH` | `data/glossary_si.json` | 7 | The editable English–Sinhala farm glossary |
| `AGRIVIBE_DEMO_FARMERS` | `farmer-101,farmer-102` | 4 | Extra demo farmers in the frontend's picker, comma-separated |

An invalid value (for example `SPECIALIST_TIMEOUT_S=0`) stops the backend at startup with a validation error
that names the setting.

## New API surface

`POST /chat` returns four new fields:

- `missing`: the specialists that failed or timed out this turn.
- `status`: `answered`, or `needs_clarification`.
- `language`: `en` or `si`.
- `sources`: the documents the answer cites, with file, page, `doc_id`, `status`, `effective_from` and a quote.

| Route | Case | What it does |
|---|---|---|
| `GET /memory/{user_id}` | 4 | What AgriVibe remembers about the farmer |
| `DELETE /memory/{user_id}` | 4 | Deletes everything saved for that farmer |
| `POST /documents` (`status`, `effective_from`) | 6 | Upload a PDF as `current` or `old`, with the date it takes effect |
| `POST /search` (`include_old`) | 6 | Search current documents only, or old ones too |

## Tests

Each folder has its own suite with fakes. None of them needs keys or network.

```bash
cd backend    && uv run pytest     # agents, API, guardrails, every extension case, the golden set's shape
cd fieldsat   && uv run pytest
cd frontend   && uv run pytest
cd market-mcp && uv run pytest
```

The real-model evaluation (golden set, LLM judge, CI gate) is described in [docs/evaluation.md](docs/evaluation.md).
