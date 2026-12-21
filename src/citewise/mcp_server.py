"""Model Context Protocol server: lets Claude Desktop, Claude Code, IDEs and other MCP clients use the assistant.

    citewise-mcp                      # stdio transport (what desktop clients launch)

Claude Desktop config (claude_desktop_config.json):

    {"mcpServers": {"citewise": {"command": "citewise-mcp",
        "env": {"OPENAI_API_KEY": "...", "SERPLY_API_KEY": "..."}}}}
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .feedback import STRATEGIES, score_report
from .guard import precheck
from .tools.citation_tool import format_references

mcp = FastMCP("citewise")


@mcp.tool()
def check_question(question: str) -> dict:
    """Free, instant check that a question is specific enough to research (no LLM call)."""
    verdict = precheck(question)
    return {"researchable": verdict is None, "reason": verdict.reason if verdict else ""}


@mcp.tool()
def research(question: str, strategy: str = "auto") -> dict:
    """Run the full multi-agent pipeline (plan, web research, analysis, writing). Takes 1-3 minutes and uses API credits.

    strategy: "auto" lets the contextual bandit decide, or one of focused / balanced / thorough.
    Returns the report path, the report text, the reward breakdown and the estimated cost.
    """
    from pathlib import Path

    from .main import run

    if strategy != "auto" and strategy not in STRATEGIES:
        return {"error": f"strategy must be auto or one of {sorted(STRATEGIES)}"}
    rec = run(question, strategy)
    if rec.get("status") == "completed":
        rec["report"] = Path(rec["report_path"]).read_text(encoding="utf-8")
    return rec


@mcp.tool()
def score_markdown_report(markdown: str, target_sources: int = 5, min_words: int = 400, max_words: int = 1500) -> dict:
    """Score any Markdown research report with the assistant's transparent reward (structure, sources, grounding...)."""
    return score_report(markdown, target_sources, min_words, max_words).to_dict()


@mcp.tool()
def build_references(sources_json: str) -> str:
    """Turn a JSON list of {title, url} sources into a numbered, de-duplicated References section."""
    return format_references(sources_json)


@mcp.tool()
def learning_stats() -> dict:
    """What the bandits have learned so far, run count and estimated spend."""
    from .main import stats

    return stats()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
