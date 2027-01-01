# Agent Framework

Local, retrieval-driven agent for discovering APIs, planning multi-step calls, answering from documents, and inspecting its own registry — through a chat UI.

It does not dump every registered tool into the model. Hybrid search shortlists a handful of candidates, then a single LangGraph agent recommends or plans from that shortlist. Bundled REST specs (55 operations) are a demo catalog; any JSON/YAML file with a `paths` map can be imported.

API payloads and status codes in the UI are **expected results from specifications, not live execution**.

**Working demo:** [video on Google Drive](https://drive.google.com/file/d/17q6FUWSEaxEVOmU-SNAkbr79BICheiEw/view?usp=sharing)

## Key features

- Natural-language chat with up to five isolated in-memory sessions
- Hybrid tool retrieval: BM25 + Qwen embeddings, fused with Reciprocal Rank Fusion
- Single-API recommendations and sequential multi-step plans (not executed)
- Document RAG over imported PDF, Markdown, or text
- System Search over registered tools, services, config, and recent traces
- Follow-up handling from session history and extracted parameters
- Local Qwen via Ollama — no cloud LLM or embeddings

## Architecture

One LangGraph with three nodes. The router is a lightweight intent classifier; only the shortlist (or retrieved excerpts) reaches Qwen.

```mermaid
flowchart TD
    A[Chat UI] --> B[Session]
    B --> C[Router]
    C -->|API| D[Hybrid retriever]
    C -->|Knowledge| E[RAG]
    C -->|System| F[System Search]
    D --> G[Advisor]
    E --> G
    F --> G
    G --> H[Response + trace]
```

LangGraph is used because the path is explicit (route → retrieve → advise) and the state is shared. Independent multi-agent chatter is unnecessary for tool shortlisting.

## How it works

**Router.** Classifies the turn as API recommendation, knowledge, or system inspection using phrase patterns. “How do I create an invoice?” is an API request; “How does invoicing work?” is knowledge.

**Registry.** Specs under `data/api_specs/` (and `POST /api/tools/import`) become `ApiTool` records: method, path, parameters, examples. Retrieval never scans the raw files at query time.

**Hybrid retrieval.** BM25 matches identifiers and verbs; `qwen3-embedding:0.6b` matches phrasing such as “get the money returned.” RRF (`k=60`) plus a small exact-name boost produces a top-K shortlist (`FINAL_TOP_K=5`). The advisor sees that shortlist, not the full registry — the same bound if the catalog grows to hundreds or thousands of tools.

**Advisor.** For a single operation it returns up to three ranked alternatives. If the request contains multiple actions (for example create and send), it builds an ordered plan with `depends_on` and `$steps` output references. Qwen can refine the plan when `USE_LLM_ADVISOR=true`; otherwise ranking and verb matching are used. Missing essential values can surface as a clarification question.

**RAG.** Knowledge questions search chunked documents (size 900, overlap 120) independently from the tool index. Answers are grounded in those excerpts, with document names attached.

**System Search.** Registry counts, services, categories, allow-listed config, and recent session traces — not documentation and not API execution.

**Sessions.** Five chats in process memory. History is used to rewrite follow-ups (“change the amount to $100”) and to keep extracted parameters. Nothing is written to a database; restarting the process clears state. In-memory storage keeps the prototype aligned with the retrieval problem instead of introducing extra infrastructure.

## Scalability and design decisions

Hybrid retrieval was chosen so exact API tokens and natural language both work, at the cost of maintaining two indexes. Local Qwen avoids hosted APIs and keeps data on the machine; the 8B chat model is optional because embeddings plus ranking already produce a usable shortlist. A retrieval cap — not the registry size — determines how much the LLM sees.

## Technology stack

| Layer | Choice |
|---|---|
| Backend | Python 3.11+, FastAPI, Uvicorn (one worker) |
| Graph | LangGraph |
| Chat / embeddings | Ollama `qwen3:latest`, `qwen3-embedding:0.6b` (1024-d) |
| Lexical search | BM25 (`rank-bm25`) |
| Frontend | React 18, Vite, TypeScript, Tailwind CSS |
| State | In-process sessions and traces |

## Installation and setup

Requires Git, Python 3.11+, Node.js 18+, and [Ollama](https://ollama.com).

```bash
git clone https://github.com/vichubenzene/Agent-Framework.git
cd Agent-Framework

ollama pull qwen3-embedding:0.6b
ollama pull qwen3:latest

copy .env.example .env          # Windows
# cp .env.example .env          # macOS / Linux

cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate
pip install -r requirements.txt

cd ../frontend
npm install
npm run build

cd ../backend
python -m app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Optional: `USE_LLM_ADVISOR=true` in `.env` (default) lets Qwen reorder plans; ranking still works if Ollama chat is down. Embeddings should be installed for hybrid mode.

```bash
cd backend
python -m pytest -q
```

Import another spec: `curl -F "file=@spec.json" http://127.0.0.1:8000/api/tools/import`  
Import docs: `curl -F "file=@notes.md" http://127.0.0.1:8000/api/knowledge/import`

Chat: `POST /api/chat` with `{ "session_id", "message" }`. Other routes: `/health`, `/api/system/status`, `/api/tools`, `/api/sessions`.

## Example conversations

**API.** “Create an invoice for $50” → ranked create-invoice recommendation with method, path, example body, and cURL from the spec.

**Plan.** “Create and send an invoice for $50” → two-step plan; send depends on the create response id. Nothing is called.

**Follow-up.** “Change the amount to $100” → uses the prior invoice context and updates the extracted amount.

**Knowledge.** “How does invoicing work?” → answer grounded in `data/knowledge/` (or imported files), with source names.

**System.** “How many registered tools are loaded?” or “What tools are available for invoices?” → registry metadata from System Search.

## Project structure

```
Agent-Framework/
├── data/api_specs/          # bundled REST specs
├── data/knowledge/          # optional markdown/PDF/text
├── backend/app/
│   ├── agent/               # LangGraph router, retriever, advisor
│   ├── registry/            # spec parser and tool catalog
│   ├── retrieval/           # BM25, embeddings, RRF
│   ├── tools/               # planner, RAG, system search
│   ├── sessions/
│   └── main.py
└── frontend/src/            # chat, cards, plans, traces
```

## Author

[Viswanathan S](https://github.com/vichubenzene)
