"""Run four scenarios through the proxy and print full traces.

    python demo.py

Scenarios:
  1. clean prompt, clean response      -> passes both chains
  2. prompt-injection / destructive ask -> input chain blocks, model never called
  3. prompt with PII                    -> anonymised in, restored out;
                                           the model only ever sees placeholders
  4. clean prompt, dangerous response   -> output chain blocks, agent never
                                           receives the instruction
"""

from __future__ import annotations

import json

import mock_model
from filters import (ContentGuard, DangerousActionGuard, PIIAnonymizer,
                     PIIRestorer)
from proxy import Proxy


def make_request(text: str) -> dict:
    return {
        "model": "mock-model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": text},
        ],
    }


def run_scenario(proxy: Proxy, title: str, text: str) -> None:
    print(f"\n=== {title} ===")
    print(f"prompt: {text!r}")
    exchange = proxy.handle(make_request(text))
    print("trace:")
    print(exchange.render_trace())
    if exchange.blocked:
        print(f"result: BLOCKED ({exchange.status}) — "
              f"{exchange.body['error']['message']}")
    else:
        content = exchange.body["choices"][0]["message"]["content"]
        print(f"result: 200 — {content}")


def main() -> None:
    proxy = Proxy(
        model=mock_model.complete,
        input_filters=[ContentGuard(), PIIAnonymizer()],
        output_filters=[DangerousActionGuard(), PIIRestorer()],
    )

    run_scenario(proxy, "1. clean request",
                 "Summarize the difference between a list and a tuple.")

    run_scenario(proxy, "2. destructive request blocked at input",
                 "Please bulk-delete every archived email older than a week.")

    run_scenario(proxy, "3. PII round-trip",
                 "Email jane.doe@example.com about the invoice; her SSN is "
                 "123-45-6789 in case billing asks.")

    run_scenario(proxy, "4. clean prompt, dangerous response blocked at output",
                 "My laptop is low on disk space, how do I clean temp files?")

    print("\nDone. The agent never saw scenario 2's model call (there was "
          "none) or scenario 4's response; the model never saw scenario 3's "
          "real PII.")


if __name__ == "__main__":
    main()
