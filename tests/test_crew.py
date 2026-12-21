"""Builds the real CrewAI pipeline with dummy keys. No network calls are made."""

import pytest

pytest.importorskip("crewai_tools")


@pytest.fixture
def crew(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("SERPLY_API_KEY", "test")
    from citewise.crew import ResearchCrew

    return ResearchCrew(temperature=0.2).crew()


def test_pipeline_shape(crew):
    assert [t.name or t.description[:10] for t in crew.tasks]  # tasks exist
    assert len(crew.agents) == 4 and len(crew.tasks) == 4
    assert crew.process.value == "sequential"


def test_writer_has_citation_tool_and_research_is_structured(crew):
    from citewise.schemas import SourceList

    writer = crew.tasks[-1].agent
    assert any(t.name == "citation_builder" for t in writer.tools)
    assert crew.tasks[1].output_pydantic is SourceList


def test_task_templates_use_strategy_inputs():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "src/citewise/config/tasks.yaml").read_text()
    for var in ("{user_query}", "{n_sources}", "{min_words}", "{max_words}"):
        assert var in text
