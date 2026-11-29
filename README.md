# Agentic RAG Assistant

A document Q&A app where an agent decides whether a question needs retrieval. Upload a PDF, Markdown, or text file, ask a question, and watch the assistant either answer directly or call `search_documents`, then return an answer with citations and the tool trace.

This is a small production-style codebase for that loop: a typed FastAPI service, Postgres with pgvector, a Next.js workspace, and an eval runner that scores retrieval and answer quality. It runs with no API keys. A deterministic fake model and a hashing embedder cover tests, CI, and the demo. OpenAI-compatible endpoints and AWS Bedrock are configuration changes, not code changes.

The sample library is original writing (a fictional "Harbor" search API, indexing notes, an incident note, and a one-page collection policy). Nothing here is drawn from an employer codebase.

## Architecture

```mermaid
flowchart LR
  UI["Next.js workspace"] -->|JSON and SSE| API["FastAPI"]
  API --> Ingest["Ingestion"]
  API --> Chat["Chat service"]
  Ingest --> Chunk["Chunker"]
  Ingest --> Embed["Embeddings"]
  Chat --> Agent["Agent loop"]
  Agent --> LLM["Chat model"]
  Agent --> Search["Retrieval"]
  Embed --> DB[("Postgres + pgvector")]
  Search --> DB
  LLM --> Fake["Fake"]
  LLM --> OpenAI["OpenAI-compatible"]
  LLM --> Bedrock["AWS Bedrock"]
  Eval["evals runner"] --> Agent
  Eval --> Report["Markdown and JSON report"]
```

| Layer | Responsibility |
| --- | --- |
| `backend/app/api` | HTTP: uploads, the library, conversations, and the SSE chat stream |
| `backend/app/services` | Chunking, ingestion, retrieval, the agent loop, and persistence of a turn |
| `backend/app/repositories` | SQLAlchemy queries for documents and conversations |
| `backend/app/llm` | Provider interface. Fake, OpenAI-compatible, and Bedrock |
| `backend/evals` | Curated questions, scoring, and the report |
| `frontend` | Upload, library, streaming chat, citations, and the agent trace |

Requests are logged as structured JSON. The agent, retrieval, and ingestion paths open OpenTelemetry spans. Spans are exported only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set (for example `http://localhost:4318/v1/traces`).

## How the agent works

Each question is a short tool loop, capped by `AGENT_MAX_STEPS` (default 4).

1. The model receives a system prompt, recent turns, and one tool: `search_documents(query)`.
2. If it returns a tool call, the service embeds the query, reads the nearest chunks from pgvector (cosine distance), and sends the numbered passages back.
3. The model may call the tool again with a reformulated query when the first passages miss. The prompt tells it to stop after two searches.
4. When it returns prose, that text is written to the client as Server-Sent Events, word by word, along with the passages it actually retrieved.

The stream events are `tool_call`, `tool_result`, `token`, `done`, and `error`. `done` carries the saved message id, the citations, and the step list. The UI renders `[1]` markers as links to those passages and keeps the trace collapsible.

Greetings and "what can you do?" are specified as direct answers. The fake model follows that rule so the demo shows both branches: a question about the library searches; a greeting does not.

The fake chat model is not a language model. It calls `search_documents` with the user's question, and if that result shares almost no wording with the question it searches once more with the content words. The final turn quotes the retrieved sentences with the highest overlap and keeps their citation numbers. The fake embedder is a hashing trick: each token lands in a bucket with a sign, and the vector is L2-normalized. Overlapping wording ranks together, which is enough to retrieve the sample library without a key. It is not semantic. Set `EMBEDDING_PROVIDER` to replace it.

With a real model, the same loop and the same tool schema are used. The OpenAI-compatible client speaks the public chat-completions API over httpx, so the base URL can be OpenAI, Ollama, vLLM, or another compatible server. Bedrock uses the Converse API for tools and Titan for embeddings, with credentials from the normal boto3 chain.

## How evals work

`make eval` loads `backend/evals/dataset.json`, indexes `docs/sample`, and runs each question through the agent in-process. It does not start the HTTP server and it does not keep chat rows.

Three scores:

- **Retrieval hit-rate.** For a document question, a hit means a retrieved chunk came from the expected file. For the greeting, a hit means the agent did not search.
- **Correctness.** Fraction of the expected facts present in the answer.
- **Faithfulness.** Fraction of answer sentences whose content words are supported by the retrieved passages. A direct answer with no passages is not penalised.

When `LLM_PROVIDER=fake`, those checks are lexical. When a real chat model is configured, the same model is asked to return JSON scores for faithfulness and correctness, and the lexical checks are the fallback if that JSON cannot be parsed. The runner writes `backend/evals/reports/latest.md` and `latest.json`, and exits non-zero if hit-rate, correctness, or faithfulness fall below the floors in `evals/runner.py`. In fake mode the curated set currently scores 1.00 on all three. That is a property of this dataset and the fake model, not a claim about a production system.

## Quickstart

Docker Compose is the path that matches CI's database. You need Docker, and nothing else.

```bash
docker compose up --build
```

Open [http://localhost:3000](http://localhost:3000). Choose **Index the sample library**, then ask "What is the rate limit on the Harbor search API?". The trace should show `search_documents`, and the answer should cite the Harbor guide. "Hello, what can you do?" should answer without a search.

The API is at [http://localhost:8000/api/health](http://localhost:8000/api/health) and the OpenAPI document is at [http://localhost:8000/docs](http://localhost:8000/docs).

No `.env` file is required. Both providers default to `fake`.

### With a real model

```bash
cp .env.example .env
```

For an OpenAI-compatible server, set:

```bash
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
EMBEDDING_DIMENSIONS=384
```

`text-embedding-3-small` accepts a shortened dimension, so 384 matches the column created by the default migration. If you would rather store 1536, set `EMBEDDING_DIMENSIONS` before the first boot and reset the volume (`docker compose down -v`) so the migration creates the wider column.

For Bedrock:

```bash
LLM_PROVIDER=bedrock
EMBEDDING_PROVIDER=bedrock
EMBEDDING_DIMENSIONS=1024
BEDROCK_REGION=us-east-1
```

Titan Text Embeddings v2 only supports 256, 512, and 1024. Export AWS credentials in the environment Compose can see (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and optionally `AWS_SESSION_TOKEN`). Do not commit them.

Switching embedding models means re-indexing. `docker compose down -v` drops the volume; the next `up` migrates a fresh database, and you upload or index the samples again.

### Without Docker

The backend expects Postgres 16 with pgvector, Python 3.12, and [uv](https://docs.astral.sh/uv/). The frontend expects Node 22.

```bash
createdb rag   # or use the Compose database on localhost:5432
cp .env.example .env
make install
make dev-api    # terminal 1: migrate, then uvicorn
make dev-web    # terminal 2: next dev
```

`make test` runs pytest against `DATABASE_URL`. `make eval` writes the report. `make ci` runs lint, type checks, pytest, the eval, and the frontend tests.

## Tests and CI

Backend tests cover chunking, the hashing embedder against the sample questions, the agent loop (including a second search when the first result is empty), OpenAI and Bedrock payload encoding, the scorer, and the HTTP API with the fake providers. Frontend tests cover SSE parsing, citation splitting, and byte formatting. `npm run typecheck` and `npm run lint` cover the rest of the UI. GitHub Actions runs all of that on a pgvector service, in fake mode, with no secrets.

The TypeScript client is generated from the FastAPI OpenAPI schema (`frontend/openapi.json` → `frontend/lib/api-types.ts`). CI fails if the committed schema or client drifts.

## Design decisions

- **One embedding width per database.** pgvector's column is `vector(N)`. N is chosen when the migration runs and defaults to 384. Changing it is a new migration plus a re-index, not a silent cast.
- **Fake mode is a real code path**, not a pile of `if testing` branches in the API. Tests, CI, and the demo construct the same agent and the same retrieval service. Only the model objects differ.
- **httpx instead of the OpenAI SDK.** The integration target is the public REST shape, which compatible servers implement more consistently than SDK-specific helpers.
- **Ingestion is synchronous** inside the upload request, with a 5 MB limit. There is no queue. That keeps the demo and the failure mode obvious. A worker belongs on the roadmap once files are large enough to time out a request.
- **The tool loop is not token-streamed from the provider.** A turn is either a tool call or an answer. The answer is then chunked onto the SSE stream. The fake provider pauses briefly between words so the trace is visible; real providers are not delayed. Streaming tokens out of the provider, including partial tool-call deltas, would slot into the same event types.
- **Citations are the passages the tool returned**, numbered by the agent and stored with the message. The model is asked to use those numbers. The UI does not trust free-form source names invented in the prose.
- **Evals call the agent in-process** so `make eval` does not depend on a running server. The lexical grader is intentionally simple. It catches a retriever that fetches the wrong file and an answer that drops an expected fact. It will not catch a fluent paraphrase that avoids the fact's wording; the LLM judge is there for that, when a real model is configured.
- **No background job table, no auth, no multi-tenant collections.** The product is one local library. Adding accounts before the loop was solid would have been scope dressed up as architecture.

## Roadmap

- Stream provider tokens, including tool-call deltas, through the existing SSE events.
- A re-index endpoint for when the embedding model changes, instead of resetting the volume by hand.
- A queue for ingestion once uploads are larger than a request should hold.
- More eval cases, including questions the library cannot answer, and a check that the model says so.
- Hybrid retrieval (the hashing embedder is lexical already; a real deployment would add a keyword index beside the vectors).

## License

MIT. See [LICENSE](LICENSE). Copyright 2026 Tiago Serra.
