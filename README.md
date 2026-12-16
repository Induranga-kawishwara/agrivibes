# AgriVibe — Multi-Agent Paddy Advisory for Sri Lankan Farmers

AgriVibe is a conversational multi-agent advisory system for paddy farmers in Sri Lanka. This repository includes the baseline system plus all seven extension cases:

1. **Case 1 — The Fifth Specialist**: `market-mcp/` FastMCP server + Market Agent (`ask_market_agent`).
2. **Case 2 — Slow and Broken Tools**: `SPECIALIST_TIMEOUT_S`, `ChatResponse.missing`, and `ToolCacheMiddleware` (`TOOL_CACHE_TTL_S`).
3. **Case 3 — Safety Net**: Prompt-injection guard, Sri Lankan NIC + phone redaction, FieldOracle passage fence, and `backend/corpus_attack/`.
4. **Case 4 — Memory with Manners**: Postgres-backed LangGraph store/checkpointer (`DATABASE_URL`), change tracking, and `DELETE /memory/{user_id}`.
5. **Case 5 — Ask First**: `status: "needs_clarification"` slot-filling gate (`MAX_CLARIFICATIONS=2`).
6. **Case 6 — Old and New Documents**: `status` (`current`/`old`) + `effective_from` metadata, past-aware search, and `backend/corpus_extra/`.
7. **Case 7 — Language Layer**: Sinhala/English detection (`language`), glossary-backed translation (`backend/data/glossary_si.json`), and number/field-ID verification.

## New Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MARKET_MCP_URL` | `http://127.0.0.1:8002/mcp` | MarketMCP server URL |
| `SPECIALIST_TIMEOUT_S` | `30.0` | Per-specialist timeout in seconds (`> 0`) |
| `TOOL_CACHE_TTL_S` | `300.0` | Read-only tool cache TTL in seconds (`>= 0`) |
| `DATABASE_URL` | `None` | Postgres connection string (uses in-memory store/checkpointer if unset) |
| `MAX_CLARIFICATIONS` | `2` | Maximum consecutive clarifying questions |
| `GLOSSARY_PATH` | `data/glossary_si.json` | Path to editable English–Sinhala farm glossary |

## Run with Docker Compose

```bash
cp .env.example .env
# Fill in OPENAI_API_KEY, PINECONE_API_KEY, COPERNICUS_CLIENT_ID, COPERNICUS_CLIENT_SECRET
docker compose up -d --build
```

Open `http://localhost:7860`.

## Run Tests

```bash
cd backend && uv run pytest
cd ../fieldsat && uv run pytest
cd ../frontend && uv run pytest
cd ../market-mcp && uv run pytest
```

## Documentation
- [Extension Design Note](docs/extension.md)
- [Evaluation Report](docs/evaluation.md)
- [Deployment Guide](docs/deployment.md)
