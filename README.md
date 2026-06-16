# Personal Research Agent

A single-agent ReAct research assistant. Give it a topic, it searches the web, fetches the most relevant pages, and synthesizes a structured markdown report with citations.

Built with **LangGraph** (agent orchestration), **MCP** (Tavily web search + URL fetch as MCP servers), and **Azure OpenAI**. Exposed both as a CLI and as a FastAPI HTTP API.

---

## How it works

The agent runs a ReAct loop until it has enough information, then a second LLM call writes the report.

```
                ┌──────────────┐
   START ─────► │  researcher  │ ◄────┐
                └──────┬───────┘      │
                       │              │
              should_continue?        │
                  │       │           │
              tools?    done?         │
                  ▼       ▼           │
            ┌────────┐  ┌──────────┐  │
            │ tools  │  │summarise │  │
            └────┬───┘  └────┬─────┘  │
                 └───────────┼────────┘
                             ▼
                            END
```

**Nodes**

| Node | What it does |
|---|---|
| `researcher` | LLM turn with MCP tools bound. Either emits tool calls or stops. |
| `tools` | LangGraph `ToolNode` — executes whatever tools the researcher requested. |
| `summarise` | Second LLM call with structured output. Produces the markdown report + cited sources. |

**Tools (via MCP)**

- **Tavily** (`npx tavily-mcp`) — web search.
- **fetch** (`uvx mcp-server-fetch`) — fetch a URL and return clean markdown.

The MCP subprocesses are spawned once per Python process and reused across requests.

---

## Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** — package manager (`brew install uv` on macOS, or follow the docs).
- **Node.js** — needed for `npx` to run the Tavily MCP server.
- **Azure OpenAI** access — endpoint, key, and a chat deployment (e.g. `gpt-5.4`).
- **[Tavily API key](https://app.tavily.com)** — free tier gives 1000 searches/month.

---

## Setup

```bash
# 1. clone
git clone https://github.com/swarup4/personal-research-agent.git
cd personal-research-agent

# 2. install dependencies (creates .venv automatically)
uv sync

# 3. copy the env template and fill in your secrets
cp .env.example .env
# then edit .env — see "Configuration" below
```

---

## Configuration

All settings come from `.env` at the project root. See [.env.example](.env.example) for the full template.

| Variable | Required | Notes |
|---|:---:|---|
| `AZURE_OPENAI_ENDPOINT` | yes | e.g. `https://your-resource.openai.azure.com/` |
| `AZURE_OPENAI_API_KEY` | yes | from Azure portal |
| `AZURE_OPENAI_API_VERSION` | yes | e.g. `2025-04-01-preview` |
| `AZURE_OPENAI_CHAT_DEPLOYMENT_NAME` | yes | the deployment name (not the model name) |
| `TAVILY_API_KEY` | yes | starts with `tvly-` |
| `MAX_TOOL_ITERATIONS` | no | default 8. Lower = faster, less thorough. |
| `LANGSMITH_TRACING` | no | set to `true` to send traces to LangSmith |
| `LANGSMITH_API_KEY` | no | required if tracing is on |

---

## Running

### CLI

```bash
uv run python main.py "your research topic here"
```

Flags:
- `--show` — render the markdown report in the terminal after the agent finishes.

Example:

```bash
uv run python main.py "impact of vector databases on RAG systems" --show
```

### HTTP API (for Postman / curl / front-ends)

```bash
uv run uvicorn app.main:app --reload --port 8000
```

Endpoints:

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/research` | `{"topic": "..."}` | `{topic, report, sources}` |
| `GET` | `/health` | — | `{"status": "ok"}` |
| `GET` | `/docs` | — | Swagger UI (interactive testing) |
| `GET` | `/redoc` | — | ReDoc docs |

**Postman example**

- Method: `POST`
- URL: `http://localhost:8000/research`
- Headers: `Content-Type: application/json`
- Body (raw JSON):
  ```json
  { "topic": "impact of vector databases on RAG systems" }
  ```

A request takes **30–120 seconds** depending on how many search/fetch iterations the agent performs. Postman's default timeout (no timeout) handles this fine; if you've configured one, raise it to at least 180s.

**curl example**

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "impact of vector databases on RAG systems"}'
```

---

## Workflow — what happens on a single request

1. Client sends `POST /research` with a topic (or CLI is invoked).
2. The `researcher` LLM receives the system prompt + history. It decides to either call a tool (web search / fetch) or stop.
3. If it called a tool, the `tools` node runs the MCP call and appends the result to history; control returns to the researcher.
4. After 1–8 iterations (capped by `MAX_TOOL_ITERATIONS`), the researcher emits plain text instead of a tool call → routed to the summariser.
5. The `summarise` LLM gets the full transcript and returns a structured `{report, sources}` payload via Pydantic.
6. The API returns the JSON response; the CLI prints it (with `--show`).

Nothing is written to disk.

---

## Project structure

```
personal-research-agent/
├── main.py                  # CLI entry point
├── app/                     # FastAPI layer
│   ├── main.py              # FastAPI app + lifespan (warms graph & MCP client once)
│   ├── schemas.py           # Pydantic request/response models
│   └── routers/
│       └── research.py      # POST /research, GET /health
├── src/
│   ├── config.py            # pydantic-settings, loads .env
│   ├── graph.py             # LangGraph StateGraph wiring
│   ├── agents/
│   │   ├── researcher.py    # researcher node + should_continue
│   │   └── summariser.py    # summariser node + ReportOutput schema
│   ├── tools/
│   │   └── mcp_tools.py     # MultiServerMCPClient (Tavily + fetch)
│   ├── services/
│   │   └── llm.py           # AzureChatOpenAI factory
│   └── models/
│       └── state.py         # ResearchState TypedDict + Source schema
├── tests/
├── .env.example
├── pyproject.toml
└── uv.lock
```

---

## Tech stack

- **[LangGraph](https://github.com/langchain-ai/langgraph)** — agent state machine.
- **[langchain-mcp-adapters](https://github.com/langchain-ai/langchain-mcp-adapters)** — wraps MCP servers as LangChain tools.
- **[tavily-mcp](https://github.com/tavily-ai/tavily-mcp)** — web search MCP server (Node).
- **[mcp-server-fetch](https://pypi.org/project/mcp-server-fetch/)** — URL → markdown MCP server (Python, run via `uvx`).
- **[langchain-openai](https://github.com/langchain-ai/langchain-openai)** — Azure OpenAI client.
- **[FastAPI](https://fastapi.tiangolo.com/)** + **[Uvicorn](https://www.uvicorn.org/)** — HTTP layer.
- **[pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)** — typed config from `.env`.
- **[Rich](https://rich.readthedocs.io/)** — pretty CLI output.
- **[uv](https://docs.astral.sh/uv/)** — dependency / venv manager.

---

## Tuning

- **Make it faster:** lower `MAX_TOOL_ITERATIONS` in `.env` (e.g. 4). Caps the loop at the cost of less thorough research.
- **Better reports:** raise `MAX_TOOL_ITERATIONS` (max 20) or use a stronger Azure deployment.
- **Trace runs:** set `LANGSMITH_TRACING=true` and add `LANGSMITH_API_KEY` to see every LLM/tool call in the LangSmith UI.

---

## Troubleshooting

- **`npx: command not found`** — install Node.js. Tavily's MCP server runs via `npx`.
- **`uvx: command not found`** — install `uv` (it provides `uvx` for running Python tools in throwaway envs).
- **Long API request hangs** — normal. A research run is 30–120s. Don't kill it before ~150s.
- **`AuthenticationError` from Azure** — check `AZURE_OPENAI_ENDPOINT` (full `https://...openai.azure.com/`), `AZURE_OPENAI_API_KEY`, and that the deployment name matches what's in the Azure portal (it's the deployment name, not the model name).
