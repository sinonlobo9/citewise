"""Typed contracts between agents. Structured outputs replace 'please return JSON' prompts."""

from __future__ import annotations

from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator


class Source(BaseModel):
    title: str = Field(min_length=1)
    # A plain string (validated below) rather than pydantic's HttpUrl type: CrewAI stores task
    # outputs as JSON, and HttpUrl objects are not JSON-serializable.
    url: str
    snippet: str = ""

    @field_validator("url")
    @classmethod
    def _must_be_http_url(cls, v: str) -> str:
        v = v.strip()
        parsed = urlparse(v)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("url must be a full http(s) URL")
        return v


class SourceList(BaseModel):
    sources: list[Source] = Field(default_factory=list)
    note: str = Field("", description="Why fewer sources than requested were found, if applicable.")
