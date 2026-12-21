# Changelog

All notable changes to CiteWise are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-21

First public release. Rebuilt from a course project whose evaluation passed 2 of 5 test cases.

### Added

- Four-agent CrewAI pipeline with structured outputs
- Query guard for vague and nonsensical questions
- Deterministic report reward and a real CitationBuilderTool
- UCB1 and LinUCB bandits over research strategies, per-run cost tracking
- MCP server for Claude Desktop and other MCP clients; 33 tests
