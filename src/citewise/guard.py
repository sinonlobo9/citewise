"""Query guard: refuse to research questions that are empty, vague or nonsensical.

v1 of this project produced a generic report for "Research topic please." and a fully
hallucinated report for "asdkjhaskdjh quantum potato protocol 9999?". The guard runs
*before* the expensive multi-agent pipeline:

1. a free deterministic pre-check (empty, too short, gibberish tokens), then
2. one cheap LLM call that returns a structured ``QueryAssessment``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from pydantic import BaseModel, Field, ValidationError

_TOKEN = re.compile(r"[A-Za-z]+")
_GIBBERISH = re.compile(r"[bcdfghjklmnpqrstvwxz]{5,}", re.I)  # "y" excluded: rhythms, crypts


class QueryAssessment(BaseModel):
    researchable: bool
    reason: str = ""
    suggested_query: str = Field("", description="A sharper, researchable version of the question.")


def precheck(query: str) -> QueryAssessment | None:
    """Return a rejection without calling any model, or ``None`` if the query may proceed."""
    q = query.strip()
    words = _TOKEN.findall(q)
    if not q:
        return QueryAssessment(researchable=False, reason="The question is empty.")
    if len(words) < 3:
        return QueryAssessment(researchable=False, reason="The question is too short to research.")
    gibberish = [w for w in words if len(w) > 20 or _GIBBERISH.search(w)]
    if gibberish:
        return QueryAssessment(
            researchable=False, reason=f"Unrecognised term(s): {', '.join(gibberish)}. Please check the spelling."
        )
    return None


ASSESS_PROMPT = """You decide whether a request can be answered with web research.
Reply with JSON only: {{"researchable": true|false, "reason": "...", "suggested_query": "..."}}
Mark it NOT researchable if it is too vague to have a specific answer (e.g. "research topic please"),
refers to things that do not appear to exist, or is not a question. If not researchable,
suggest a sharper question in suggested_query.

Request: {query}"""


def assess(query: str, llm_call: Callable[[str], str]) -> QueryAssessment:
    early = precheck(query)
    if early is not None:
        return early
    raw = llm_call(ASSESS_PROMPT.format(query=query.strip()))
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        return QueryAssessment(**json.loads(match.group(0) if match else raw))
    except (json.JSONDecodeError, ValidationError, TypeError):
        # If the checker itself fails, do not block the user: proceed and let the planner handle it.
        return QueryAssessment(researchable=True, reason="assessment unavailable")
