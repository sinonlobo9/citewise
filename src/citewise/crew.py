"""CrewAI wiring: four agents in a sequential pipeline."""

from __future__ import annotations

import os

from crewai import LLM, Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import ScrapeWebsiteTool, SerplyWebSearchTool

from .schemas import SourceList
from .tools import CitationBuilderTool

DEFAULT_MODEL = "openai/gpt-4o-mini"


def make_llm(temperature: float) -> LLM:
    return LLM(model=os.getenv("CITEWISE_LLM", DEFAULT_MODEL), temperature=temperature)


@CrewBase
class ResearchCrew:
    """Planner -> web researcher -> analyst -> writer."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, temperature: float = 0.5, verbose: bool = False) -> None:
        self.temperature = temperature
        self.verbose = verbose

    def _agent(self, name: str, tools: list) -> Agent:
        return Agent(
            config=self.agents_config[name],
            tools=tools,
            llm=make_llm(self.temperature),
            allow_delegation=False,
            max_iter=15,
            inject_date=True,
            verbose=self.verbose,
        )

    @agent
    def research_orchestrator(self) -> Agent:
        return self._agent("research_orchestrator", [])

    @agent
    def web_research_specialist(self) -> Agent:
        return self._agent("web_research_specialist", [SerplyWebSearchTool(), ScrapeWebsiteTool()])

    @agent
    def evidence_synthesizer_and_analyst(self) -> Agent:
        return self._agent("evidence_synthesizer_and_analyst", [])

    @agent
    def technical_research_writer(self) -> Agent:
        return self._agent("technical_research_writer", [CitationBuilderTool()])

    @task
    def controller_planning_task(self) -> Task:
        return Task(config=self.tasks_config["controller_planning_task"])

    @task
    def research_task(self) -> Task:
        return Task(config=self.tasks_config["research_task"], output_pydantic=SourceList)

    @task
    def analysis_task(self) -> Task:
        return Task(config=self.tasks_config["analysis_task"])

    @task
    def writer_task(self) -> Task:
        return Task(config=self.tasks_config["writer_task"])

    @crew
    def crew(self) -> Crew:
        return Crew(agents=self.agents, tasks=self.tasks, process=Process.sequential, verbose=self.verbose)
