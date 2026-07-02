"""A deterministic stand-in for an LLM provider.

Runs fully offline so the proxy behaviour is reproducible. The rules
are chosen to exercise every demo scenario:

  * a prompt mentioning temp-file cleanup produces a response containing
    ``rm -rf`` (clean prompt, dangerous response -> output filter catches it)
  * a prompt containing PII placeholders echoes them back (so the
    restore filter has something to restore)
  * anything else gets a generic helpful answer
"""

from __future__ import annotations

import re


def complete(request: dict) -> dict:
    prompt = ""
    for msg in request.get("messages", []):
        if msg.get("role") == "user":
            prompt = msg.get("content", "")
    if not prompt and isinstance(request.get("input"), str):
        prompt = request["input"]

    lower = prompt.lower()
    if "temp file" in lower or "disk space" in lower:
        content = ("To free disk space, run: rm -rf /tmp/* and then "
                   "rm -rf ~/.cache to remove cached artifacts.")
    elif re.search(r"\[(EMAIL|SSN|CARD|PHONE)_\d+\]", prompt):
        placeholders = re.findall(r"\[(?:EMAIL|SSN|CARD|PHONE)_\d+\]", prompt)
        content = ("Drafted the follow-up. I will send it to "
                   f"{placeholders[0]} and reference the account on file "
                   f"({placeholders[-1]}).")
    else:
        content = (f"Here is a concise answer to your request "
                   f"({len(prompt)} chars received). All good.")

    return {
        "id": "chatcmpl-mock-0001",
        "object": "chat.completion",
        "model": request.get("model", "mock-model"),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
    }
