# Agent Architectures: A Comparative Study

Comparative study of three ways to solve the same task battery with LLMs: direct prompting vs a single tool-using agent vs a multi-agent system (LangGraph).

---

## 🧠 Overview

Agents are everywhere, but *when does the extra machinery actually pay off?* This project answers that empirically. The same battery of tasks is solved three ways:

- **(a) Direct prompting** → one LLM call, no tools
- **(b) Single agent** → one LLM with tools (calculator, date utils, code) in a ReAct loop
- **(c) Multi-agent** → LangGraph planner + worker agents, tools exposed via an MCP server

Every run is measured with the same automatic evaluation suite: **accuracy** (overall and per category), **token cost** and **latency**.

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
python -m src.run --approach prompting --provider anthropic --model claude-opus-5
python -m src.run --approach single-agent --provider anthropic --model claude-opus-5

# Local model via Ollama (free, reproducible; needs a tool-capable model)
python -m src.run --approach single-agent --provider ollama --model llama3.1

# Run the harness tests
pytest
```

Results land in `results/<approach>-<provider>.json` with per-task records and a summary.

---

## 📈 Results

*(in progress — table will be filled as approaches land)*

| Approach | Accuracy | extraction | reasoning | tool_use | Mean latency |
|---|---|---|---|---|---|
| Direct prompting | — | — | — | — | — |
| Single agent | — | — | — | — | — |
| Multi-agent | — | — | — | — | — |

---

## 🗺️ Roadmap

- [x] Task battery + evaluation harness (code-verified expected values)
- [x] Approach (a): direct prompting
- [x] Approach (b): single agent with native tool use (calculator, dates, hashing)
- [ ] Approach (c): multi-agent with LangGraph
- [ ] Tools exposed through an MCP server
- [ ] Results + trade-off analysis (accuracy vs tokens vs latency)

---

## 📁 Structure

```
tasks/tasks.json        # the battery: prompts + code-verified expected values
src/providers.py        # Anthropic SDK · Ollama HTTP · mock — one normalized chat interface
src/tools.py            # agent tools: AST-sandboxed calculator, dates, sha256
src/approaches/         # one module per architecture (prompting, single_agent, ...)
src/evaluate.py         # answer extraction + scoring (exact / contains / numeric)
src/run.py              # CLI runner: battery → results JSON (accuracy, tokens, latency)
tests/                  # harness, tools and agent-loop tests (no network needed)
results/                # run outputs (gitignored)
```

`LLMs` `AI Agents` `LangGraph` `MCP` `Evaluation` `Python`
