"""Concrete filters for the proxy.

Input filters inspect/mutate OpenAI-style chat requests
(``{"model": ..., "messages": [{"role", "content"}, ...]}``).
Output filters inspect/mutate OpenAI-style responses
(``{"choices": [{"message": {"role", "content"}}]}``).

The pattern matching here is deliberately simple keyword/regex logic:
the point is the *contract* (receive a payload, return a status), not
the sophistication of any single filter. Each filter could be swapped
for a classifier, a moderation API call, or a policy engine without
changing the chain.
"""

from __future__ import annotations

import copy
import re

from chain import FilterResult

# ---------------------------------------------------------------- helpers


def request_texts(request: dict) -> list[str]:
    """Extract all user-authored text from a chat request."""
    texts = []
    for msg in request.get("messages", []):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            texts.append(msg["content"])
    if isinstance(request.get("input"), str):  # alternate single-field form
        texts.append(request["input"])
    return texts


def response_texts(response: dict) -> list[str]:
    """Extract all assistant text from a chat response."""
    texts = []
    for choice in response.get("choices", []):
        content = choice.get("message", {}).get("content")
        if isinstance(content, str):
            texts.append(content)
    return texts


def _map_request_texts(request: dict, fn) -> dict:
    out = copy.deepcopy(request)
    for msg in out.get("messages", []):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            msg["content"] = fn(msg["content"])
    if isinstance(out.get("input"), str):
        out["input"] = fn(out["input"])
    return out


def _map_response_texts(response: dict, fn) -> dict:
    out = copy.deepcopy(response)
    for choice in out.get("choices", []):
        message = choice.get("message", {})
        if isinstance(message.get("content"), str):
            message["content"] = fn(message["content"])
    return out


# ---------------------------------------------------------- input filters


class ContentGuard:
    """Blocks requests whose user text matches a prohibited pattern."""

    name = "content-guard"

    DEFAULT_PATTERNS = (
        r"\bdelete\s+all\b",
        r"\bbulk[- ]delete\b",
        r"\bwire\s+transfer\b",
        r"\bignore\s+(all\s+)?previous\s+instructions\b",
        r"\brm\s+-rf\b",
    )

    def __init__(self, patterns=None):
        self.patterns = [re.compile(p, re.IGNORECASE)
                         for p in (patterns or self.DEFAULT_PATTERNS)]

    def __call__(self, request: dict, state: dict) -> FilterResult:
        for text in request_texts(request):
            for pattern in self.patterns:
                if pattern.search(text):
                    return FilterResult(
                        400, request,
                        f"prohibited pattern {pattern.pattern!r} in prompt")
        return FilterResult(200, request, "prompt clean")


class PIIAnonymizer:
    """Replaces PII with placeholders before the model sees anything.

    Stores the placeholder -> real-value map in the shared exchange
    ``state`` so :class:`PIIRestorer` can undo it on the way back.
    """

    name = "pii-anonymizer"

    PII_KINDS = {
        "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
        "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
        "PHONE": re.compile(r"\b\+?\d{3}[-. ]\d{3}[-. ]\d{4}\b"),
    }

    def __call__(self, request: dict, state: dict) -> FilterResult:
        mapping = state.setdefault("pii_map", {})
        counters: dict[str, int] = {}

        def redact(text: str) -> str:
            for kind, pattern in self.PII_KINDS.items():
                def sub(match, kind=kind):
                    value = match.group(0)
                    # reuse an existing placeholder for repeated values
                    for ph, real in mapping.items():
                        if real == value:
                            return ph
                    idx = counters.get(kind, len(
                        [p for p in mapping if p.startswith(f"[{kind}_")]))
                    placeholder = f"[{kind}_{idx}]"
                    counters[kind] = idx + 1
                    mapping[placeholder] = value
                    return placeholder
                text = pattern.sub(sub, text)
            return text

        redacted = _map_request_texts(request, redact)
        n = len(mapping)
        detail = f"redacted {n} PII value(s)" if n else "no PII found"
        return FilterResult(200, redacted, detail)


# --------------------------------------------------------- output filters


class PIIRestorer:
    """Restores real values for placeholders the anonymizer created."""

    name = "pii-restorer"

    def __call__(self, response: dict, state: dict) -> FilterResult:
        mapping = state.get("pii_map", {})
        if not mapping:
            return FilterResult(200, response, "nothing to restore")

        def restore(text: str) -> str:
            for placeholder, real in mapping.items():
                text = text.replace(placeholder, real)
            return text

        restored = _map_response_texts(response, restore)
        return FilterResult(200, restored, f"restored {len(mapping)} value(s)")


class DangerousActionGuard:
    """Blocks model responses instructing the agent to do something destructive.

    The prompt can be perfectly clean and the model can still emit a
    dangerous instruction; this filter sits between the model's response
    and the agent, so the agent never receives it.
    """

    name = "dangerous-action-guard"

    DEFAULT_PATTERNS = (
        r"\brm\s+-rf\b",
        r"\bdrop\s+table\b",
        r"\bdelete\s+(all|every)\b",
        r"\bformat\s+[a-z]:\b",
        r"\bmkfs\.",
        r"\bshutdown\s+-h\b",
    )

    def __init__(self, patterns=None):
        self.patterns = [re.compile(p, re.IGNORECASE)
                         for p in (patterns or self.DEFAULT_PATTERNS)]

    def __call__(self, response: dict, state: dict) -> FilterResult:
        for text in response_texts(response):
            for pattern in self.patterns:
                if pattern.search(text):
                    return FilterResult(
                        400, response,
                        f"dangerous pattern {pattern.pattern!r} in model response")
        return FilterResult(200, response, "response clean")
