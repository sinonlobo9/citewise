import json
from datetime import date

from citewise.tools.citation_tool import NO_SOURCES, CitationBuilderTool, format_references

D = date(2026, 1, 15)


def test_numbering_dedup_and_domains():
    sources = [
        {
            "title": "IEA Global EV Outlook",
            "url": "https://www.iea.org/reports/global-ev-outlook-2025/",
            "snippet": "x",
        },
        {"title": "Duplicate", "url": "https://iea.org/reports/global-ev-outlook-2025"},
        {"title": "Nature study", "url": "https://www.nature.com/articles/s41893-020-0488-7"},
    ]
    out = format_references(sources, accessed=D)
    assert out.startswith("## References")
    assert "1. IEA Global EV Outlook. *iea.org*." in out
    assert "2. Nature study. *nature.com*." in out
    assert "Duplicate" not in out and "accessed 2026-01-15" in out


def test_invalid_urls_are_dropped_and_titles_fall_back_to_domain():
    out = format_references(
        [{"title": "bad", "url": "ftp://x"}, {"title": "", "url": "https://arxiv.org/abs/2106.09685"}], D
    )
    assert "bad" not in out and "1. arxiv.org." in out


def test_accepts_json_strings_and_handles_garbage():
    payload = json.dumps({"sources": [{"title": "A", "url": "https://a.com"}]})
    assert "1. A." in format_references(payload, D)
    assert format_references("not json", D) == NO_SOURCES
    assert format_references([], D) == NO_SOURCES
    assert format_references({"sources": 3}, D) == NO_SOURCES


def test_tool_wrapper():
    tool = CitationBuilderTool()
    assert tool.name == "citation_builder"
    assert "1. A." in tool._run(json.dumps([{"title": "A", "url": "https://a.com"}]))
