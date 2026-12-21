# CiteWise

### Multi-agent research reports with verified citations, a transparent reward, and a bandit that learns how to research

**CiteWise is a four-agent CrewAI pipeline that turns a question into a cited research report, refuses questions it cannot research honestly, scores every report with a transparent reward, learns which research strategy suits each kind of question, and plugs into any MCP client such as Claude Desktop.**

[![CI](https://github.com/sinonlobo9/citewise/actions/workflows/ci.yml/badge.svg)](https://github.com/sinonlobo9/citewise/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

```mermaid
flowchart LR
    Q[Question] --> G{Query guard}
    G -->|vague / nonsense| X[Ask for clarification]
    G -->|ok| B[UCB bandit picks strategy]
    B --> P[Planner] --> R[Web researcher<br/>Serply + scraper] --> A[Analyst] --> W[Writer<br/>+ CitationBuilderTool]
    W --> M[Markdown report]
    M --> S[Reward: structure, sources,<br/>diversity, grounding, length]
    H[Optional human rating 1-5] --> S
    S -->|update| B
```

## What changed from v1, and why

v1 was built in CrewAI Studio for a course. Its own [evaluation](docs/Evaluation_Report.pdf) passed **2 of 5** test cases strictly: it produced a generic report for *"Research topic please."* and a fully hallucinated report for *"asdkjhaskdjh quantum potato protocol 9999?"*. Reviewing the code also showed that the "RL reward" existed only as a sentence inside an agent's prompt, and the custom citation tool was still the CrewAI template stub.

| Problem in v1 | Fix in v2 |
|---|---|
| Vague and nonsense questions produced confident reports (T4, T5 failed) | **Query guard**: a free deterministic gibberish check, then one cheap structured LLM call that returns `{researchable, reason, suggested_query}`. Rejected questions never reach the expensive pipeline. |
| Reward was computed by the LLM inside a prompt | **Deterministic reward in Python** with five interpretable components, unit-tested |
| No learning actually happened | **UCB1 bandit** over three research strategies; state persists across runs; optional human ratings |
| `CitationBuilderTool` was a template stub | Real tool: validates URLs, de-duplicates (`www.`, trailing slash), numbers references to match `[n]` markers |
| Researcher returned "JSON" by request | **Pydantic structured output** (`SourceList`) for the research task |
| Model hard-coded | Any LiteLLM model via `CITEWISE_LLM` (OpenAI, Anthropic, local Ollama, ...) |
| One strategy for every question | **LinUCB contextual bandit** chooses a strategy per question from its features (comparison, definition, forecast, ...) |
| No cost visibility | **Per-run token and cost estimates**, totals in `citewise stats` |
| Only usable from its own CLI | **MCP server**: Claude Desktop, Claude Code, Cursor and other MCP clients can call it as a tool |
| No tests, template README | 33 tests, CI, regression suite built from the original T1–T5 cases |

## The reward

Each component is in [0, 1] and reported separately, so a low score says what to fix.

| Component | Weight | Measures |
|---|---|---|
| grounding | 0.30 | share of references actually cited in the text, **minus** citations to references that don't exist |
| structure | 0.20 | title, Abstract, Key Takeaways, Limitations, References present |
| sources | 0.20 | distinct references relative to the strategy's target |
| length | 0.20 | word count inside the strategy's band |
| diversity | 0.10 | share of references from distinct domains |

A human rating (1–5) is blended 50/50 with the automatic score. These are *proxies*: they catch missing citations, invented reference numbers, one-site reports and padding, but they cannot verify that a cited page supports a claim.

## The learning loop

The bandit chooses among three strategies per run:

| Strategy | Sources | Report length | Writer temperature |
|---|---|---|---|
| focused | 3 | 230–700 words | 0.3 |
| balanced | 5 | 360–1,100 words | 0.5 |
| thorough | 7 | 530–1,600 words | 0.5 |

UCB1 tries every strategy, then favors the one with the best average reward while still exploring uncertain ones. `citewise simulate` demonstrates this offline with simulated rewards (no API calls); with true means of 0.62 / 0.74 / 0.68 and noise, it identifies "balanced" as best after 300 runs:

![UCB simulation](docs/bandit_simulation.png)

### Per-question strategy choice (LinUCB)

UCB1 finds the single best strategy overall. But a definition question is usually best answered briefly while a comparison deserves depth. The default policy is a **LinUCB contextual bandit**: it models each strategy's reward as a linear function of seven question features and explores where its estimate is uncertain. In a simulation where the best strategy depends on question type, LinUCB learns the right choice for each type, and its cumulative regret after 600 runs is 8.2 versus 65.1 for UCB1 (`citewise simulate --contextual`). Both learners are updated on every real run, so they can be compared on your own usage; set `CITEWISE_BANDIT=ucb` to switch.

![LinUCB vs UCB1](docs/contextual_vs_global.png)

This is a bandit, not full reinforcement learning: a strategy is chosen once per run and there is no multi-step credit assignment. That is the right tool when each episode is expensive (here, several LLM calls and web requests).

## Results

The regression suite (`citewise-eval`, the five test cases from the original evaluation) now passes **5 of 5**, up from 2 of 5 in the first version. The two previously failing cases, a vague request and a nonsense question, are now refused by the query guard instead of producing a generic or hallucinated report.

Measured with a local Llama 3.1 8B model through Ollama and Serply web search; the average research run took about 340 seconds on a MacBook Air. An example output, with reviewer notes on its weaknesses, is in [docs/example_report.md](docs/example_report.md).

## Quickstart

```bash
git clone https://github.com/sinonlobo9/citewise.git
cd citewise
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # add OPENAI_API_KEY and SERPLY_API_KEY

pytest -q                   # 33 tests, no API keys needed
citewise run "How will electric vehicle adoption impact global CO2 emissions over the next 20 years?"
citewise feedback <run_id> --rating 4
citewise stats              # what the bandits learned, runs, estimated spend
citewise simulate --contextual  # offline LinUCB vs UCB1 demo
citewise-eval               # the T1–T5 regression suite
```

Reports are written to `reports/`, and every run (query, strategy, reward breakdown, runtime, token usage) is appended to `.citewise_state/runs.jsonl`.

## Use it from Claude Desktop or any MCP client

`citewise-mcp` starts a [Model Context Protocol](https://modelcontextprotocol.io) server exposing five tools: `check_question`, `research`, `score_markdown_report`, `build_references` and `learning_stats`. Add it to `claude_desktop_config.json`:

```json
{"mcpServers": {"citewise": {"command": "citewise-mcp",
  "env": {"OPENAI_API_KEY": "sk-...", "SERPLY_API_KEY": "..."}}}}
```

## Project structure

```
src/citewise/
  crew.py                  4 agents, sequential process, configurable LLM
  config/                  agents.yaml, tasks.yaml (templated with strategy inputs)
  guard.py                 query guard (pre-check + structured LLM assessment)
  schemas.py               Pydantic contracts between agents
  tools/citation_tool.py   CitationBuilderTool
  feedback/reward.py       deterministic report reward
  feedback/bandit.py       UCB1 over strategies, persisted to JSON
  feedback/contextual.py   LinUCB contextual bandit over question features
  feedback/cost.py         token cost estimates
  mcp_server.py            MCP server (`citewise-mcp`)
  feedback/store.py        JSONL run log
  main.py                  `research` CLI
  evaluate.py              `citewise-eval` regression suite
evals/queries.yaml         T1–T5 from the v1 evaluation, with expected behavior
docs/                      original v1 report and evaluation (PDF)
tests/                     citations, reward, bandit, guard, crew construction
```

## Limitations and next steps

- The reward cannot check that a source supports the sentence citing it. Next step: an LLM-as-judge faithfulness check on a sample of claims, calibrated against human ratings.
- The v2 regression results are not yet recorded here; `citewise-eval` writes them to `evals/last_run.json`.
- The contextual bandit's features are hand-written keyword cues; sentence embeddings would generalise better once there are enough real runs.
- Cost estimates use a configurable price table and will drift from your provider's real prices.
- Observability: export traces to an LLM tracing tool to inspect token cost per agent.

## License

MIT — see [LICENSE](LICENSE).
