# Filter chains for a model proxy

Trace how a local Python proxy checks a chat request before a model call
and checks the response before returning it. A deterministic mock model
makes all four examples reproducible offline.

## Run the demo

Run this command from the repository root with Python 3.10 or newer.
The demo uses only the standard library.

```bash
python demo.py
```

Each trace lists the filters that ran, their status codes and the reason
for each decision. Look for the model stage to see whether the request
reached the model.

| Scenario | What to look for |
| --- | --- |
| Clean exchange | Both chains pass and the proxy returns 200. |
| Blocked request | The input guard returns 400 before the model runs. |
| Personal data | The model sees placeholders. The response restores their original values. |
| Blocked response | The model runs, then the output guard returns 400 and withholds the reply. |

## How it works

![The proxy filters prompts before the mock model and checks responses before restoring private values.](docs/architecture.svg)

[Proxy.handle](proxy.py) creates a new state dictionary and trace for each
exchange. Both chains share that state, which lets the anonymizer and
restorer use the same placeholder map. The first filter to return a status
of 400 or higher ends the chain.

[chain.py](chain.py) defines the filter result and trace records.
[filters.py](filters.py) contains the checks and transformations.
[demo.py](demo.py) sets their order around [mock_model.py](mock_model.py).

The checks use simple patterns and can miss sensitive information.
Use synthetic inputs because the demo prints the original prompt and can
print restored values.
