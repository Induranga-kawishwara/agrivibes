# AgriVibe Deployment Guide

## 1. Server & Security Group Setup (AWS EC2 / Ubuntu)
1. Provision an Ubuntu 24.04 EC2 instance (e.g., `t3.medium`, 20 GB EBS).
2. Configure the Security Group:
   - **Inbound**: TCP `7860` from `0.0.0.0/0` (Gradio frontend only), TCP `22` from your IP only.
   - **Do NOT** open `8000` (backend), `8001` (FieldSat), `8002` (MarketMCP), or `5432` (Postgres) publicly. They communicate only over the internal Docker Compose network.
3. Install Docker and Docker Compose v2 on the server.
4. If placing Nginx / ALB in front of port `7860`, set `proxy_read_timeout 180s;` (a multi-agent decision turn can take up to 2 minutes).

## 2. Environment Configuration
1. Clone your fork onto the server.
2. Copy `.env.example` to `.env` (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
3. Fill in required secrets in `.env`:
   - `OPENAI_API_KEY`
   - `PINECONE_API_KEY`
   - `COPERNICUS_CLIENT_ID` & `COPERNICUS_CLIENT_SECRET`
   - `LANGFUSE_PUBLIC_KEY` & `LANGFUSE_SECRET_KEY`
   - `LANGFUSE_ENVIRONMENT=production`
   - `POSTGRES_PASSWORD` (strong password)

## 3. Launch & Index Documents
```bash
docker compose up -d --build
```
Verify all 5 services (`fieldsat`, `market-mcp`, `postgres`, `backend`, `frontend`) are healthy:
```bash
docker compose ps
```
Upload the current PDFs (`backend/samples/`) and old PDFs (`backend/corpus_extra/`) into FieldOracle via the backend container:
```bash
docker compose exec backend python -c "
import httpx, pathlib
for p in pathlib.Path('samples').glob('*.pdf'):
    cat = 'policy' if 'circular' in p.name else ('farm_record' if 'records' in p.name else 'cultivation_guide')
    httpx.post('http://localhost:8000/documents', files={'file': (p.name, p.read_bytes(), 'application/pdf')}, data={'category': cat, 'status': 'current', 'effective_from': '2026-01-01'})
"
```

## 4. Cost Control & Teardown
- Set a monthly spending limit on your OpenAI API key.
- Configure an AWS Budgets alert for EC2 spend.
- After viva assessment, tear down with `docker compose down -v` and terminate the EC2 instance.
