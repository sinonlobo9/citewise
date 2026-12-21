"""CitationBuilderTool: turns a list of sources into a numbered, de-duplicated References section.

The formatting logic lives in a plain function so it can be unit-tested without CrewAI or an LLM.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any
from urllib.parse import urlparse

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

NO_SOURCES = (
    "## References\n\n_No sources were found for this query, so no claims in this report are externally verified._"
)


def _normalise_url(url: str) -> str:
    p = urlparse(url.strip())
    host = p.netloc.lower().removeprefix("www.")
    return f"{host}{p.path.rstrip('/')}" + (f"?{p.query}" if p.query else "")


def format_references(sources: list[dict[str, Any]] | str, accessed: date | None = None) -> str:
    """Return a Markdown References section.

    * accepts a list of dicts or a JSON string (``{"sources": [...]}`` or a bare list)
    * drops entries without a valid http(s) URL
    * de-duplicates by normalised URL (``www.``, trailing slash and case are ignored)
    * numbers references in first-seen order so they match ``[n]`` markers in the text
    """
    if isinstance(sources, str):
        try:
            parsed = json.loads(sources)
        except json.JSONDecodeError:
            return NO_SOURCES
        sources = parsed.get("sources", []) if isinstance(parsed, dict) else parsed
    if not isinstance(sources, list):
        return NO_SOURCES

    accessed = accessed or date.today()
    seen: set[str] = set()
    lines: list[str] = []
    for src in sources:
        if not isinstance(src, dict):
            continue
        url = str(src.get("url", "")).strip()
        if urlparse(url).scheme not in {"http", "https"} or not urlparse(url).netloc:
            continue
        key = _normalise_url(url)
        if key in seen:
            continue
        seen.add(key)
        title = " ".join(str(src.get("title") or urlparse(url).netloc).split())
        domain = urlparse(url).netloc.lower().removeprefix("www.")
        lines.append(f"{len(lines) + 1}. {title}. *{domain}*. <{url}> (accessed {accessed.isoformat()})")

    if not lines:
        return NO_SOURCES
    return "## References\n\n" + "\n".join(lines)


class CitationBuilderInput(BaseModel):
    sources_json: str = Field(
        ..., description='JSON like {"sources": [{"title": "...", "url": "https://...", "snippet": "..."}]}'
    )


class CitationBuilderTool(BaseTool):
    name: str = "citation_builder"
    description: str = (
        "Formats research sources into a numbered Markdown References section. "
        "Pass the sources JSON exactly as produced by the research task. "
        "Cite them in the report body as [1], [2], ... in the same order."
    )
    args_schema: type[BaseModel] = CitationBuilderInput

    def _run(self, sources_json: str) -> str:
        return format_references(sources_json)
