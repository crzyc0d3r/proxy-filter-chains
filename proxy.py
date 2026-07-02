"""The proxy: two-sided interception around a model call.

Every exchange flows

    agent -> [input filter chain] -> model -> [output filter chain] -> agent

If any input filter blocks, the model is never called. If any output
filter blocks, the agent never sees the model's response. Safety logic
therefore lives in infrastructure the agent cannot touch: it is immune
to context-window compaction, prompt injection, and agent forgetting,
because it is not part of the agent at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from chain import FilterChain, TraceEvent


@dataclass
class Exchange:
    status: int
    body: dict
    trace: list[TraceEvent]

    @property
    def blocked(self) -> bool:
        return self.status >= 400

    def render_trace(self) -> str:
        return "\n".join(e.render() for e in self.trace)


class Proxy:
    def __init__(self, model: Callable[[dict], dict],
                 input_filters: list | None = None,
                 output_filters: list | None = None,
                 model_name: str = "mock-model"):
        self.model = model
        self.model_name = model_name
        self.input_chain = FilterChain("input", input_filters or [])
        self.output_chain = FilterChain("output", output_filters or [])

    def handle(self, request: dict) -> Exchange:
        trace: list[TraceEvent] = []
        state: dict = {}

        in_result = self.input_chain.run(request, state, trace)
        if in_result.blocked:
            return Exchange(in_result.status, {
                "error": {"type": "request_blocked",
                          "message": in_result.detail}}, trace)

        response = self.model(in_result.payload)
        trace.append(TraceEvent("model", self.model_name, 200, "generated response"))

        out_result = self.output_chain.run(response, state, trace)
        if out_result.blocked:
            return Exchange(out_result.status, {
                "error": {"type": "response_blocked",
                          "message": out_result.detail}}, trace)

        return Exchange(200, out_result.payload, trace)
