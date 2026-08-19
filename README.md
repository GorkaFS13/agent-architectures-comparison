# Agent Architectures: A Comparative Study

Comparative study of three ways to solve the same task battery with LLMs: direct prompting vs a single tool-using agent vs a multi-agent system (LangGraph).

---

## 🧠 Overview

Agents are everywhere, but *when does the extra machinery actually pay off?* This project answers that empirically. The same battery of tasks is solved three ways:

- **(a) Direct prompting** → one LLM call, no tools
- **(b) Single agent** → one LLM with native tool use (calculator, dates, hashing) in a loop
- **(c) Multi-agent** → LangGraph team: planner → workers with tools → synthesizer

Every run is measured with the same automatic evaluation suite: **accuracy** (overall and per category), **token cost**, **LLM calls** and **latency**.

```
(a) prompt ──► LLM ──► answer

(b) prompt ──► LLM ⇄ tools ──► answer

(c) prompt ──► planner ──► worker(s) ⇄ tools ──► synthesizer ──► answer
                  │
                  └────────── direct answer (task too simple for a team)
```

The multi-agent graph has a real conditional edge: if the planner judges the task trivial, it answers directly and the team is never spun up — decomposition has a cost, and measuring when it pays off is part of the study.

---

## 📊 Task battery

15 tasks across 3 categories (see `tasks/tasks.json`):

| Category | What it probes | Example |
|---|---|---|
| `extraction` | Reading precisely | "Extract the total from this invoice text" |
| `reasoning` | Multi-step logic | "Discount + tax puzzle, find the original price" |
| `tool_use` | Things LLMs can't do reliably alone | "SHA-256 of 'agent', first 8 hex chars" |

The `tool_use` category is the interesting one: tasks that are trivial with a tool and unreliable without it. Every expected value in the battery was verified with code, not by hand.

---

## 🚀 Quickstart

```bash
pip install -r requirements.txt

# Smoke test (no API key, no network)
python -m src.run --approach prompting --provider mock

# Claude (uses ANTHROPIC_API_KEY)
python -m src.run --approach prompting    --provider anthropic
python -m src.run --approach single-agent --provider anthropic
python -m src.run --approach multi-agent  --provider anthropic

# Local model via Ollama (free, reproducible; needs a tool-capable model)
python -m src.run --approach single-agent --provider ollama --model llama3.1

# Rebuild the results table below from results/*.json
python -m src.report

# Run the test suite (27 tests, no network needed)
pip install -r requirements-dev.txt && pytest
```

Results land in `results/<approach>-<provider>.json` with per-task records and a summary.

---

## 🔌 MCP server

The same four tools are exposed as a [Model Context Protocol](https://modelcontextprotocol.io) server, usable from any MCP client:

```bash
python -m src.mcp_server                              # stdio transport
claude mcp add agent-tools -- python -m src.mcp_server  # add to Claude Code
```

The server reuses the exact functions the agents call (`src/tools.py`) — one source of truth, one test suite.

---

## 📈 Results

*(pending: fill by running the three approaches against a real provider, then `python -m src.report`)*

| Approach | Provider | Accuracy | extraction | reasoning | tool_use | Tokens | Mean latency |
|---|---|---|---|---|---|---|---|
| prompting | — | — | — | — | — | — | — |
| single-agent | — | — | — | — | — | — | — |
| multi-agent | — | — | — | — | — | — | — |

**Hypotheses to verify**: direct prompting should fail the big multiplication and the hash (LLMs can't do SHA-256 mentally); the single agent should recover them at a token premium; the multi-agent should match the single agent on this battery while spending more tokens — its coordination overhead only pays off on tasks wider than these. Let's see.

---

## 🗺️ Roadmap

- [x] Task battery + evaluation harness (code-verified expected values)
- [x] Approach (a): direct prompting
- [x] Approach (b): single agent with native tool use (calculator, dates, hashing)
- [x] Approach (c): multi-agent with LangGraph (planner → workers → synthesizer)
- [x] Tools exposed through an MCP server
- [x] Results table generator (`src/report.py`)
- [ ] Results + trade-off analysis (accuracy vs tokens vs latency) on a real provider

---

## 📁 Structure

```
tasks/tasks.json            # the battery: prompts + code-verified expected values
src/providers.py            # Anthropic SDK · Ollama HTTP · mock — one normalized chat interface
src/tools.py                # agent tools: AST-sandboxed calculator, dates, sha256
src/mcp_server.py           # the same tools as an MCP server (stdio)
src/approaches/
  prompting.py              # (a) one call, no tools
  tool_loop.py              # shared tool-use loop (parallel calls, turn budget)
  single_agent.py           # (b) one agent in the tool loop
  multi_agent.py            # (c) LangGraph graph: plan ─► work ─► synthesize
src/evaluate.py             # answer extraction + scoring (exact / contains / numeric)
src/run.py                  # CLI runner: battery → results JSON (accuracy, tokens, latency)
src/report.py               # results/*.json → markdown results table
tests/                      # 27 tests: harness, tools safety, agent loops, MCP (no network)
```

`LLMs` `AI Agents` `LangGraph` `MCP` `Evaluation` `Python`
