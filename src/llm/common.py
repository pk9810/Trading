"""Shared model-response types and strict JSON-object parsing."""

import json
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str
    capped: bool = False
    finish_reason: str | None = None


def parse_json_object(text: str) -> dict | None:
    """Parse a JSON object from model output, including markdown fences and preamble."""
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    candidates = [raw]
    if raw.startswith("```"):
        chunks = raw.split("```")
        if len(chunks) >= 2:
            body = chunks[1]
            stripped = body.lstrip()
            if stripped.lower().startswith("json"):
                body = stripped[4:]
            candidates.append(body.strip())
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None
