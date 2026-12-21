"""Token cost estimates. Prices change: override with CITEWISE_PRICE_IN / CITEWISE_PRICE_OUT (USD per 1M tokens)."""

from __future__ import annotations

import os

# USD per 1M tokens (input, output). Check your provider's pricing page; these are defaults only.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
}


def price_for(model: str) -> tuple[float, float] | None:
    if os.getenv("CITEWISE_PRICE_IN") and os.getenv("CITEWISE_PRICE_OUT"):
        return float(os.environ["CITEWISE_PRICE_IN"]), float(os.environ["CITEWISE_PRICE_OUT"])
    return DEFAULT_PRICES.get(model)


def estimate_cost(usage: dict | None, model: str) -> float | None:
    """``usage`` is CrewAI's token_usage dict (prompt_tokens, completion_tokens, ...)."""
    prices = price_for(model)
    if not usage or prices is None:
        return None
    p_in, p_out = prices
    return round((usage.get("prompt_tokens", 0) * p_in + usage.get("completion_tokens", 0) * p_out) / 1e6, 6)
