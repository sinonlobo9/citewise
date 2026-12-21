"""Deterministic, explainable reward for a generated research report.

The reward is computed in Python from the final Markdown, not by asking an LLM to
grade itself. Each component is in [0, 1] and is reported separately, so a low
score tells you *what* to fix.

* structure  - required sections are present
* sources    - number of distinct references relative to the target
* diversity  - share of references from distinct domains (avoids one-site reports)
* grounding  - share of references actually cited in the body as [n], minus
               citations that point at references that do not exist
* length     - word count inside the requested band
* human      - optional 1-5 rating, blended 50/50 with the automatic score
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from urllib.parse import urlparse

REQUIRED_SECTIONS = ("abstract", "key takeaways", "limitations", "references")
WEIGHTS = {"structure": 0.2, "sources": 0.2, "diversity": 0.1, "grounding": 0.3, "length": 0.2}

_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.M)
_REF_LINE = re.compile(r"^\s*(\d+)\.\s+.*?<?(https?://[^\s>)]+)", re.M)
_CITE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")


@dataclass
class RewardBreakdown:
    structure: float
    sources: float
    diversity: float
    grounding: float
    length: float
    automatic: float
    human: float | None
    total: float
    n_references: int
    n_words: int
    dangling_citations: int

    def to_dict(self) -> dict:
        return asdict(self)


def _split_references(md: str) -> tuple[str, str]:
    m = re.search(r"^#{1,6}\s+references\s*$", md, re.I | re.M)
    return (md[: m.start()], md[m.end() :]) if m else (md, "")


def _expand(cite: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*,\s*", cite):
        if re.search(r"[–-]", part):
            a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    return out


def score_report(
    markdown: str,
    target_sources: int = 5,
    min_words: int = 400,
    max_words: int = 1500,
    human_rating: int | None = None,
) -> RewardBreakdown:
    if human_rating is not None and not 1 <= human_rating <= 5:
        raise ValueError("human_rating must be between 1 and 5")
    body, refs = _split_references(markdown)

    headings = [h.lower() for h in _HEADING.findall(markdown)]
    has_title = bool(re.search(r"^#\s+\S", markdown, re.M))
    found = sum(any(req in h for h in headings) for req in REQUIRED_SECTIONS)
    structure = (found + has_title) / (len(REQUIRED_SECTIONS) + 1)

    ref_entries = dict(_REF_LINE.findall(refs))  # number -> url (last wins)
    urls = list(dict.fromkeys(ref_entries.values()))
    n_refs = len(urls)
    sources = min(n_refs / max(target_sources, 1), 1.0)
    domains = {urlparse(u).netloc.lower().removeprefix("www.") for u in urls}
    diversity = len(domains) / n_refs if n_refs else 0.0

    cited = {n for c in _CITE.findall(body) for n in _expand(c)}
    valid = {int(k) for k in ref_entries}
    dangling = len(cited - valid)
    grounding = 0.0
    if valid:
        grounding = max(0.0, len(cited & valid) / len(valid) - dangling / max(len(cited), 1))

    n_words = len(re.findall(r"\b\w+\b", body))
    if n_words < min_words:
        length = n_words / min_words
    elif n_words > max_words:
        length = max(0.0, 1 - (n_words - max_words) / max_words)
    else:
        length = 1.0

    parts = {
        "structure": structure,
        "sources": sources,
        "diversity": diversity,
        "grounding": grounding,
        "length": length,
    }
    automatic = sum(WEIGHTS[k] * v for k, v in parts.items())
    human = None if human_rating is None else (human_rating - 1) / 4
    total = automatic if human is None else 0.5 * automatic + 0.5 * human
    return RewardBreakdown(
        **{k: round(v, 4) for k, v in parts.items()},
        automatic=round(automatic, 4),
        human=human,
        total=round(total, 4),
        n_references=n_refs,
        n_words=n_words,
        dangling_citations=dangling,
    )
