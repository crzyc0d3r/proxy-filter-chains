"""Filter-chain primitives for an AI proxy.

A *filter* is any callable object with a ``name`` attribute that takes
``(payload, state)`` and returns a :class:`FilterResult`. Filters run
sequentially; the first result with a 4xx status terminates the chain
and the model (or the agent, on the response side) never sees the
payload. Filters may also mutate the payload (enrichment, redaction)
by returning a modified copy in the result.

``state`` is a per-exchange dict shared by the input and output chains,
which is how a pair of filters (e.g. PII anonymise on the way in,
restore on the way out) coordinate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class FilterResult:
    status: int              # 200 = pass, 4xx = block
    payload: dict            # possibly-mutated payload to pass along
    detail: str = ""         # human-readable reason, shown in traces

    @property
    def blocked(self) -> bool:
        return self.status >= 400


@dataclass
class TraceEvent:
    stage: str               # "input" | "model" | "output"
    actor: str               # filter or model name
    status: int
    detail: str = ""

    def render(self) -> str:
        mark = "BLOCK" if self.status >= 400 else "pass "
        detail = f" — {self.detail}" if self.detail else ""
        return f"  [{self.stage:6}] {self.actor:<22} {self.status} {mark}{detail}"


@dataclass
class FilterChain:
    """An ordered list of filters attached to one side of the proxy."""

    stage: str                                   # "input" or "output"
    filters: list[Callable] = field(default_factory=list)

    def run(self, payload: dict, state: dict, trace: list[TraceEvent]) -> FilterResult:
        current = payload
        for f in self.filters:
            result = f(current, state)
            trace.append(TraceEvent(self.stage, f.name, result.status, result.detail))
            if result.blocked:
                return result
            current = result.payload
        return FilterResult(200, current, "chain complete")
