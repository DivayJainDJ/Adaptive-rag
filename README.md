# KnowledgeOps

## Problem

When answers are scattered across private documents, manual searching is slow and a general chat model can give a confident answer without a traceable source.

## Solution

KnowledgeOps is a local-first Adaptive RAG assistant. Upload private documents, ask questions in a persistent conversation, and open the sources behind an answer. General questions can go directly to the local model. Web searches are opt-in and use the public search terms you supply.

- **Chat** with Automatic, Documents, and Web source modes. Expand the retrieval details to inspect routing and evidence.
- **Documents** with authorized batch upload, background indexing, search, previews, deletion, and configurable chunking. Supported formats are PDF, TXT, Markdown, DOCX, CSV, and XLSX.
- **Settings** with the configured local model and theme. Inference uses Ollama with Qwen 2.5 3B by default.

## Architecture

```mermaid
flowchart TD
    UI["React chat and document library"] --> API["FastAPI authentication and authorization"]
    API --> DB["SQLite documents, jobs and conversations"]
    API --> Upload["Parse and chunk documents"]
    Upload --> Index["Workspace FAISS index and BM25 corpus"]
    API --> Route{"LangGraph query classification"}
    Route -->|General| Direct["Local model answer"]
    Route -->|Web, with consent| Search["Search and rank public passages"]
    Route -->|Documents| Retrieve["Dense + BM25 → RRF → optional cross-encoder reranking"]
    Index --> Retrieve
    Retrieve --> Grade{"Sufficient evidence?"}
    Grade -->|Bounded retry| Rewrite["Rewrite query"]
    Rewrite --> Retrieve
    Grade -->|Yes| Draft["Generate from evidence"]
    Search --> Draft
    Grade -->|No| Abstain["Insufficient-evidence response"]
    Draft --> Verify["Verify claims and citations"]
    Verify --> UI
    Abstain --> UI
    Direct --> UI
```

React, TypeScript and Vite provide the interface. FastAPI enforces user scope before accessing the SQLite catalog and private document indexes. LangGraph runs the retrieval and answer workflow. Reciprocal rank fusion (RRF) combines semantic and keyword rankings before cross-encoder reranking when the route calls for it. An optional deterministic table lookup handles clearly supported structured values.

## Technology stack

| Layer | Technology |
|---|---|
| Interface | React, TypeScript, Vite, Tailwind CSS, TanStack Query |
| API and storage | FastAPI, SQLite |
| Retrieval | FAISS, BM25, reciprocal rank fusion, FastEmbed cross-encoder |
| Workflow and inference | LangGraph, Ollama, Qwen 2.5 3B |
| Packaging | Docker Compose, Nginx |

## Screenshots

Captured in Chrome using the bundled demo documents in a disposable workspace.

![Chat with a cited answer and evidence inspector](docs/release/chat-desktop.png)

![Document library with a table preview](docs/release/documents-desktop.png)

[Settings](docs/release/settings-desktop.png) · [Login](docs/release/login-desktop.png) · [Registration](docs/release/registration-desktop.png)

Mobile [Chat](docs/release/chat-mobile.png) · [Documents](docs/release/documents-mobile.png) · [Settings](docs/release/settings-mobile.png) · [Login](docs/release/login-mobile.png) · [Registration](docs/release/registration-mobile.png)

## Run locally

Install Python 3.13, Node.js 22, and Ollama. Start Ollama, then run from the repository root:

```sh
ollama pull qwen2.5:3b
python3.13 -m venv venv
venv/bin/python -m pip install -r requirements.txt
npm --prefix frontend ci
./scripts/run-react.sh
```

Open [KnowledgeOps](http://127.0.0.1:5173) and create an account. Upload files in **Documents**, wait for indexing, then select **Documents** in the chat composer to ask a grounded question. The first indexing or reranking request can download the free embedding and reranking weights. Set `OLLAMA_MODEL` before launch to use another installed Ollama model. Web search uses Wikipedia by default and requires network access.

## Docker

Docker Compose runs the API and React static site. Keep Ollama running natively on the host so the containers can reuse the installed model and the Mac can use its GPU. Build the frontend before starting the containers, and rebuild it after UI changes.

```sh
npm --prefix frontend ci
npm --prefix frontend run build
ollama pull qwen2.5:3b
docker compose up --build -d
curl --fail http://127.0.0.1:8080/api/health
```

Open [the Docker-hosted application](http://127.0.0.1:8080). Named volumes hold accounts, conversations, documents, indexes and embedding caches. The Compose port is bound to localhost. The API connects to the host through `host.docker.internal:11434`. On Linux, set `OLLAMA_BASE_URL` if your host Ollama listener is on a different Docker-reachable address. Use `docker compose down` to stop the stack while keeping those volumes.

A proposed [public portfolio demo setup](docs/deployment.md) and a [two-minute walkthrough](docs/demo-script.md) are also available.

## Evaluation

```sh
venv/bin/python -m eval.portfolio /tmp/knowledgeops-results.json
```

The fixed suite contains 10 supported document lookups, 5 unsupported document questions, 10 general questions, and 5 web questions. The 15 document cases are paired across all three approaches. Adaptive routing is evaluated across all 30. Each supported document question has one labeled source. Recall@6 checks the first six distinct retrieved documents, answer grading checks the expected factual string or a proper abstention, and citation grading checks the supporting source and excerpt. Median and P95 include elapsed pipeline time per question and exclude indexing.

### Paired document and unsupported questions

On these 15 fixed tasks, Dense RAG scored **40.0% (6/15)** and Adaptive RAG scored **73.3% (11/15)**. The Adaptive run correctly abstained on **5/5** unsupported questions.

| Mode | Answer correct | Recall@6 | Citation evidence | Routing | Median | P95 | Avg. model calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense-vector RAG | 6/15 | 10/10 | 9/10 | — | 0.71 s | 3.06 s | 1.00 |
| Hybrid + reranker | 6/15 | 10/10 | 9/10 | — | 0.68 s | 1.63 s | 1.00 |
| Adaptive + verification | 11/15 | 10/10 | 6/10 | 15/15 | 6.29 s | 31.71 s | 0.80 |

### Adaptive routing across all 30 questions

| Mode | Answer correct | Recall@6 | Citation evidence | Routing | Median | P95 | Avg. model calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Advanced checkpoint | 28/30 | 10/10 | 13/15 | 30/30 | 3.29 s | 15.71 s | 1.47 |
| Simplified app | 22/30 | 10/10 | 8/15 | 30/30 | 8.79 s | 38.00 s | 1.30 |

These runs used Qwen 2.5 3B on an Apple M2 with 8 GB of RAM. The simplified run routed 30/30 correctly and recovered 10/10 labeled documents in the first six distinct candidates. Four document requests and one general request hit the model deadline. Two of five web questions returned supported answers and three abstained. The checkpoint finished without infrastructure failures. End-to-end latency and accuracy were worse in the simplified run. With a single run per configuration, timing variance and the model failures prevent attributing that difference to the UI or API simplification. These fixtures also had no retrieval headroom at K=6, so they do not establish an accuracy benefit from hybrid retrieval alone.

The citation evidence column checks whether the attached source and excerpt match the labeled fact independently of the answer text. Eight supported answers carried matching evidence in the simplified Adaptive run. For Web cases, the evaluator checks the cited excerpt and URL. The fixed public search terms often contain the expected name or year, so this portion exercises routing and grounding with supplied terms.

- [Simplified results and per-question records](eval/portfolio-results.json)
- [Advanced checkpoint results](eval/portfolio-before.json)
- [Earlier run during host resource contention](eval/portfolio-resource-contention.json)

The paired Dense and Hybrid runs completed during the first attempt. The final Adaptive column comes from a separate run of the unchanged fixture after Docker Desktop was stopped. To reproduce the checkpoint comparison, open a checkout of `knowledgeops-advanced-checkpoint`, copy `eval/portfolio.py` from this checkout into its `eval` directory, and run the benchmark with `--modes adaptive` using the same Ollama model and Python environment.

## Résumé bullets

- Built a LangGraph router for private documents, general knowledge, and opt-in web retrieval, matching the expected route on **30/30** labeled questions.
- Combined FAISS and BM25 retrieval with reciprocal rank fusion and a cross-encoder reranker, retrieving the labeled document in the top six for **10/10** document lookups.
- Added evidence verification and bounded corrective retrieval for unsupported queries, passing **11/15** paired document tasks versus **6/15** with the dense-only baseline and correctly abstaining on **5/5** unsupported tasks.

## Limitations

Scanned PDFs require text extraction before upload. Native PDF reading order and table layout depend on the embedded text. The small local model can miss facts, abstain with relevant evidence, or time out. The synthetic evaluation measures reproducible behavior on labeled fixtures and does not estimate production accuracy. Web results vary with provider availability and indexing.

The Git branch `codex/advanced-version` and tag `knowledgeops-advanced-checkpoint` preserve the earlier application with GraphRAG, OCR, explicit tools and Evaluation Lab. To inspect it alongside the portfolio app, run `git worktree add ../knowledgeops-advanced codex/advanced-version`.

## Verification

With the native app running on port 5173, run `npm --prefix frontend test` using Google Chrome. The browser check covers account registration and sign-in, mobile navigation, private batch upload, cited answers, persistent chat, preview, deletion and sign-out. Run `venv/bin/python -m eval.core_check` for fixture-based ingestion and authorization checks across all six supported formats. The remaining core backend checks are listed in the [CI workflow](.github/workflows/offline-check.yml). The Compose smoke test verified the built frontend, API health, registration and logout through the proxy, and a general-knowledge answer from host Ollama.

## Technical interview

> I built a private document assistant that routes each question to general knowledge, local evidence, or an opt-in web search. The document route combines FAISS semantic search with BM25 keyword matching using reciprocal rank fusion, then reranks when needed. If the evidence is weak, the graph can rewrite the query and retry within a budget. The answer stage verifies claims and citations against the selected passages. I evaluated retrieval separately from routing so each number has a clear denominator.

The three-path design was inspired by [Adaptive-Rag](https://github.com/dhruvsinghal09/Adaptive-Rag). KnowledgeOps uses its existing FastAPI, SQLite, FAISS, LangGraph and React implementation.
