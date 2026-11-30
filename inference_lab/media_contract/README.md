# media-contract

The versioned media generation contract on its own: request/result types, the
`MediaClient` / `MediaJob` protocols, error envelopes, `FakeMediaClient` (for
application tests) and `HttpMediaClient` (for a running server). Standard
library only, no dependencies, and it never imports the serving code.

## Install (pinned tag)

```bash
pip install "git+https://github.com/DS-Jerry-in-Taiwan/modular-llm-serving@<tag>#subdirectory=inference_lab"
```

`#subdirectory=inference_lab` selects `inference_lab/pyproject.toml`. That
project ships exactly one top-level package, `media_contract` (this directory).
Nothing else from the repository is installed.

```python
from media_contract import CONTRACT_VERSION, FakeMediaClient, HttpMediaClient, MediaGenerationRequest

client = FakeMediaClient()                      # or HttpMediaClient("http://127.0.0.1:8000")
job = client.submit(MediaGenerationRequest(
    request_id="r1", kind="t2v", config_id="h3-sulphur3-q3km-turbo8", prompt="fox",
    width=480, height=832, frames=124, seed=7))
outcome = job.wait(timeout=5)
video = client.fetch_asset(outcome.output.asset_id)
```

Inside this repository the same code is imported as `inference_lab.media_contract`.
All imports in the package are relative, so both names run the same source.

## Versions

The package version and the wire `contract_version` are set together in
`version.py` (`PACKAGE_VERSION`, `CONTRACT_VERSION`). The package major number
always equals `contract_version`. A change that bumps `contract_version` is a
new major release. Changes that keep the wire contract are minor or patch releases.

| Package version (`media_contract.__version__`) | `contract_version` (`CONTRACT_VERSION`) |
|---|---|
| 1.0.0 | 1 |

Pin the tag, then check `media_contract.CONTRACT_VERSION` in your application
if you need to know the contract version at runtime.
