# Scalable Agentic API Recommender

Local API recommendation system. It shortlists PayPal (and other imported) APIs from in-memory specs, then returns a documented recommendation. **It never executes payments, invoices, payouts, or any live financial API.**

Three LangGraph agents:

1. **Router** — API recommendation vs system status
2. **Retriever** — hybrid search (BM25 + local Qwen embeddings)
3. **Advisor** — presents the top 3 matches (highest to lowest)

Runtime is RAM-only: no database, no persisted chat, no persisted indexes.

## Requirements

- Python 3.11+
- Node.js 18+ (to build the UI)
- [Ollama](https://ollama.com) running locally
- Models:
  - `qwen3:latest` (optional advisor; embeddings work without it)
  - `qwen3-embedding:0.6b` (hybrid retrieval)

## Setup

```bash
# 1. Clone
git clone https://github.com/vichubenzene/Agent-Framework.git
cd Agent-Framework

# 2. Local models
ollama pull qwen3:latest
ollama pull qwen3-embedding:0.6b

# 3. Env
copy .env.example .env          # Windows
# cp .env.example .env          # macOS / Linux

# 4. Python backend
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

# 5. Frontend
cd ../frontend
npm install
npm run build

# 6. Run (from backend/)
cd ../backend
python -m app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health).

Optional: `cd frontend && npm run dev` for Vite on port 5173 (proxies `/api` to the backend).

Set `USE_LLM_ADVISOR=true` in `.env` if you want Qwen to pick among the shortlist. Default is retrieval ranking only (faster).

## Bundled APIs

Official PayPal OpenAPI specs under `data/api_specs/paypal/`:

| Spec | Typical operations |
| --- | --- |
| Invoicing v2 | create / send / list invoices, templates, QR codes |
| Payments v2 | authorizations, captures, refunds |
| Payouts batch v1 | create batch payout, get payout, payout items |
| Customer disputes v1 | list / get / provide evidence |
| Catalogs products v1 | create / list catalog products |
| Reporting transactions v1 | transaction search / reporting |

Import extra OpenAPI, Postman, or internal JSON via `POST /api/tools/import`. Registry stays in memory until the process restarts.

## Example questions in the UI

Use the chat box or these starters:

**Invoices**

- Create an invoice for $50
- What invoice APIs are available?
- Create and send an invoice for $50 to a customer
- Recommend the PayPal API to create a draft invoice

**Payouts**

- Recommend the PayPal API to create a batch payout
- How do I look up a payout item?

**Payments**

- Recommend the API to capture an authorized payment
- Refund a PayPal payment

**Disputes**

- Search open customer disputes
- Recommend the API to get a customer dispute by ID

**Catalog / reporting**

- Create a catalog product
- Recommend the transactions reporting API

**System (router, no API pick)**

- How many registered tools are loaded?
- What model is configured?

The UI shows **one** of the top 3 matches at a time. Use ← / → to move from highest match to 3rd. Results are labeled documented / expected / illustrative. Nothing is called on PayPal.

## HTTP API

Base URL: `http://127.0.0.1:8000`

### Health and registry

```http
GET  /health
GET  /api/system/status
GET  /api/tools
GET  /api/tools/categories
GET  /api/tools/{tool_id}
POST /api/tools/import
POST /api/knowledge/import
```

### Sessions (max 5, in memory)

```http
GET    /api/sessions
POST   /api/sessions
GET    /api/sessions/{session_id}
PATCH  /api/sessions/{session_id}
DELETE /api/sessions/{session_id}
POST   /api/sessions/{session_id}/clear
GET    /api/sessions/{session_id}/traces
```

### Chat (recommendation)

```http
POST /api/chat
Content-Type: application/json

{
  "session_id": "<id from POST /api/sessions>",
  "message": "Recommend the PayPal API to create a draft invoice"
}
```

Response includes `recommended_apis` (up to 3), `answer_summary`, retrieval scores, and `execution: not_executed`.

Quick smoke test:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/api/sessions -H "Content-Type: application/json" -d "{}"
curl -s -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" ^
  -d "{\"session_id\":\"SESSION_ID\",\"message\":\"Recommend the PayPal API to create a draft invoice\"}"
```

## Tests

```bash
cd backend
.venv\Scripts\python.exe -m pytest -q
```

## Notes

- No OpenAI key. Embeddings are local `qwen3-embedding:0.6b`.
- `API_EXECUTION_ENABLED=true` is rejected. Live execution is not in this version.
- Chat sessions and the vector index live only in this process.
