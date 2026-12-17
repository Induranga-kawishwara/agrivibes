# Deployment guide

How to run the full AgriVibe stack on one server with live data, from nothing. It takes about 20 minutes.

## What runs where

| Service | Port | Public? | Talks to |
|---|---|---|---|
| `frontend` (Gradio) | 7860 | **yes**, the only one | `backend` over HTTP |
| `backend` (FastAPI, agents) | 8000 | no | `fieldsat`, `market-mcp` (MCP), `postgres`, Pinecone, OpenAI, Langfuse |
| `fieldsat` (FieldSat MCP, live Copernicus + Open-Meteo) | 8001 | no | Copernicus, Open-Meteo |
| `market-mcp` (MarketMCP, made-up prices) | 8002 | no | — |
| `postgres` (farmer memory, conversations) | 5432 | no | — |

Only `frontend` has a `ports:` entry in `compose.yaml`. The other services are reachable only inside the Compose
network, by service name.

When one service goes down:

- **FieldSat down.** The weather and farm-context specialists fail or time out, `missing` names them, and the
  answer says so. Knowledge and market questions still work.
- **MarketMCP down.** Price questions answer "price information is unavailable".
- **Postgres down.** The backend can't save or read memory. Compose restarts it (`restart: unless-stopped`).
- **Backend down.** The frontend shows an error and recovers when the backend is back. Memory survives in Postgres.

## 1. Server

1. Launch an EC2 instance (or any VM): Ubuntu 24.04, `t3.medium` (2 vCPU, 4 GB), 20 GB disk.
2. Security group, inbound:
   - TCP **7860** from `0.0.0.0/0` (the frontend);
   - TCP **22** from **your IP only** (SSH).

   Nothing else. Never open 8000, 8001, 8002 or 5432.
3. Install Docker Engine and the Compose plugin:
   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker ubuntu && newgrp docker
   docker compose version
   ```

## 2. Code and secrets

```bash
git clone https://github.com/<you>/agrivibes.git ~/agrivibes
cd ~/agrivibes
cp .env.example .env
chmod 600 .env
nano .env
```

Fill in:

- `OPENAI_API_KEY`, `PINECONE_API_KEY`, `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET`,
  `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`.
- `POSTGRES_PASSWORD`: a long random value made of letters and digits only, because it goes into a URL
  (`openssl rand -hex 24`).
- Keep `LANGFUSE_ENVIRONMENT=production`.

Secrets live only in this `.env` on the server, readable by its owner. `.env` is in `.gitignore`, and every
`Dockerfile`'s `.dockerignore` keeps it out of the images. Compose passes it to containers at runtime.

## 3. Start

```bash
docker compose up -d --build
docker compose ps        # all five services "healthy" or "running"
docker compose logs backend | grep -E "FieldSat tools|MarketMCP tools"
```

Production settings are already in the images and `compose.yaml`:

- **No auto-reload.** Uvicorn runs without `--reload`, one worker.
- **`LANGFUSE_ENVIRONMENT=production`.**
- **The frontend waits up to 180 s for a turn** (`AGRIVIBE_TIMEOUT`).
- **`restart: unless-stopped`** on every service.

## 4. Index the documents

The PDFs are not in the backend image. Copy them in and upload the current ones and the old copies (Case 6):

```bash
docker compose cp backend/samples backend:/tmp/samples
docker compose cp backend/corpus_extra backend:/tmp/corpus_extra
docker compose cp backend/scripts/index_documents.py backend:/tmp/index_documents.py
docker compose exec backend python /tmp/index_documents.py /tmp/samples /tmp/corpus_extra
```

Each line prints `status effective_from file: N chunks`. Running it again overwrites the same chunks rather
than duplicating them. Do **not** upload `corpus_attack/` to the production index: those PDFs are poisoned on
purpose, for the eval index only.

## 5. Check it

1. Open `http://<public-ip>:7860` from another network (a phone on mobile data works). Ask
   "Is my field SL-PADDY-MINNERIYA stressed?".
2. In Langfuse → Traces, filter `environment = production`: the turn appears, with its specialist spans.
3. From your laptop, `curl -m 5 http://<public-ip>:8000/health` must **time out**: the backend is not public.

## 6. Reverse proxy or load balancer (optional)

A decision question can take two minutes. Any proxy in front of port 7860 needs a timeout of at least 180 s.
For nginx, with HTTPS from certbot:

```nginx
location / {
    proxy_pass http://127.0.0.1:7860;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_read_timeout 180s;
    proxy_send_timeout 180s;
}
```

With a proxy, open 80/443 instead of 7860, and set `FRONTEND_PORT=127.0.0.1:7860` in `.env` so Gradio is only
reachable through the proxy. On an AWS ALB, set the idle timeout to 180 s.

## 7. Continuous deployment (optional)

`.github/workflows/deploy.yml` runs on every push to `main`. It first runs all four folders' tests. Only if they
pass does it SSH to the server, reset the checkout to `origin/main` and run `docker compose up -d --build`. It
needs three repository secrets:

- `DEPLOY_HOST`: the server's address;
- `DEPLOY_USER`: `ubuntu`;
- `DEPLOY_SSH_KEY`: a private key whose public half is in the server's `~/.ssh/authorized_keys`.

The SSH rule must then also allow GitHub's runners, or use a self-hosted runner. The workflow expects the
checkout at `/home/ubuntu/agrivibes`.

## 8. Operating it

| Task | Command |
|---|---|
| Logs | `docker compose logs -f backend` |
| Redeploy by hand | `git pull && docker compose up -d --build` |
| Failure demo: FieldSat down | `docker compose stop fieldsat` … `docker compose start fieldsat` |
| Failure demo: market down | `docker compose stop market-mcp` … `docker compose start market-mcp` |
| Restart (memory must survive) | `docker compose restart backend` |
| Forget a farmer | `docker compose exec backend python -c "import httpx; print(httpx.delete('http://localhost:8000/memory/farmer-101').json())"` |
| Back up memory | `docker compose exec postgres pg_dump -U agrivibe agrivibe > backup.sql` |

If MarketMCP is down when the backend **starts**, the backend still starts but has no Market Agent until it is
restarted. Restart the backend after bringing MarketMCP back.

## 9. Cost control and teardown

- **OpenAI.** Set a monthly budget on the project (Settings → Limits). Use a key for this project only.
- **AWS.** Billing → Budgets: a monthly cost budget with an e-mail alert at 80 %.
- **Pinecone, Langfuse.** The free plans; nothing to set.
- **Teardown, after the viva:**
  ```bash
  docker compose down -v        # removes containers and the Postgres volume
  ```
  Then terminate the EC2 instance, delete its security group and any Elastic IP, and revoke the OpenAI key
  and the Copernicus OAuth client.
