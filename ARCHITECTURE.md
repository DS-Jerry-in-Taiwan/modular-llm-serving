# Architecture: local multi-engine serving and the V1 lab

This repository runs local inference on one machine with one GPU. Three local paths share configuration validation, acquisition, process ownership, telemetry and evidence primitives:

| Path | Entry point | GPU ownership |
| --- | --- | --- |
| V1 cold lab | `python -m inference_lab` CLI, `/api/*` demo | each job starts, uses and reaps its own llama-server |
| V2 resident text | `python -m inference_lab.demo --execution-mode resident`, `/api/v2/runs` | one `AdmissionQueue` + one `ResidentSupervisor` keep one llama-server resident |
| Multi-engine serving | the same launcher with `--media`, plus `/api/v2/media` | the same queue and supervisor own llama-server **and** ComfyUI, one engine at a time |

The V2 text design (admission, streaming, durable ledger, LLMOps) is recorded in the ADRs under `docs/architecture/`. Multi-engine serving is described [below](#multi-engine-serving); the V1 lab follows it. `modal_llama_smoke.py` and the registered `src/llama.cpp` submodule keep their independent Modal/Gemma deployment role and are not part of these paths.

## Source layout

```text
inference_lab/
  __init__.py
  __main__.py                 # python -m inference_lab
  cli.py                      # CLI command orchestration
  config.py                   # schema version and validated pinned config
  acquisition.py              # verify/download the pinned public artifact
  preflight.py                # read-only diagnostics and preflight command
  runtime.py                  # owned llama-server process group and bounded HTTP
  telemetry.py                # host probes, resource sampling, response metrics
  artifacts.py                # unique run allocation, hashes, exclusive JSON writes
  v2_baseline.py, v2_metrics.py  # V2 resident measurement and baseline packaging
  evaluation/
    tasks.py                  # dataset, automatic filters, suite, manual review
    baseline.py               # repeated measurements and baseline review
    comparison.py             # evidence validation and single-factor comparison
    adapter.py                # V1 cold / V2 resident inference adapter
  serving/
    supervisor.py             # ResidentSupervisor: one engine, built per engine profile
    admission.py              # AdmissionQueue: one FIFO for text and media jobs
    streaming.py              # ordered chunks and terminal event
    observability.py          # correlated events, metrics, redaction
  v2_contracts/schema.py      # V2 text request/response/event/error schemas
  media_contract/             # media contract + MediaClient seam (standalone package)
  pyproject.toml              # builds only the `media-contract` distribution
  media/
    profiles.py               # engine profile loader (fails closed)
    validation.py             # pre-queue media validation, ModelVerifier
    assets.py                 # content-addressed AssetStore
    local_client.py           # LocalMediaClient over the AdmissionQueue
    comfyui_engine.py         # ComfyUIEngine adapter
    fake_engine.py            # GPU-free FakeMediaEngine
    graphs/{__init__,h3,ltx25}.py  # named ComfyUI graph templates
  llmops/                     # durable SQLite ledger, registry, offline gates
  deployment/                 # fail-closed local deployment identity/manifest
  demo.py                     # permanent launcher for python -m inference_lab.demo
  web/
    server.py                 # HTTP routes, static assets, startup/shutdown CLI
    jobs.py                   # V1 DemoManager, V2 ResidentDemoManager
    media_mode.py             # wires text + media into one queue/supervisor
    static/{index.html,app.js,style.css}
experiments/                  # pinned JSON configs and versioned six-case dataset
experiments/engine_profiles/  # pinned media engine profiles (<config_id>.json)
scripts/media_gpu_smoke.py    # manual real-GPU smoke for multi-engine serving
results/                      # historical versioned derived results
```

## Multi-engine serving

`--execution-mode resident --media` calls `web.media_mode.build_media_mode`, which builds one `ResidentDemoManager` whose `AdmissionQueue` and `ResidentSupervisor` serve both the V2 text routes and the media routes. The supervisor's factory takes an engine profile: the text profile returns the owned llama-server, a catalog profile with `engine_kind: "comfyui"` returns a `ComfyUIEngine`, and `"fake-media"` returns the GPU-free `FakeMediaEngine`. There is no separate GPU lock or daemon: the engine switch between jobs is the GPU arbitration.

```mermaid
flowchart TD
  App[Application e.g. video-studio] --> Seam[MediaClient seam]
  Seam --> Http[HttpMediaClient]
  Seam -. tests .-> Fake[FakeMediaClient]
  Http --> Routes[web.server /api/v2/media]
  TextClient[Text client] --> V2[web.server /api/v2/runs]
  Routes --> Local[LocalMediaClient]
  V2 --> Manager[ResidentDemoManager]
  Local --> Queue[AdmissionQueue: one FIFO, one active job]
  Manager --> Queue
  Queue --> Validate[media_validator: profiles, ModelVerifier, AssetStore]
  Queue --> Sup[ResidentSupervisor.ensure profile]
  Sup --> Llama[llama-server]
  Sup --> Comfy[ComfyUIEngine]
  Comfy --> Graphs[media/graphs templates]
  Comfy --> Assets[(AssetStore outside the repo)]
  Local --> Assets
```

### Admission, engine switch and idle release

- **Admission.** Text requests get token/context admission. A `MediaGenerationRequest` is already contract-valid (`invalid_request` is raised on construction); before queueing, `media_validator` checks, in order, `unknown_config`, `unsupported_parameters` (profile limits such as frame grid and maximum size), `asset_not_found` and `model_unavailable`. Text and media share one request-ID and idempotency namespace; a reused ID with a different request is `idempotency_conflict`. A media job's input assets are pinned in the store from admission until the job is terminal.
- **Engine switch.** Before each job the worker calls `ResidentSupervisor.ensure(job.profile)`. The same profile (by `config_id`) reuses the resident engine; a different profile stops the resident engine fully and then starts the required one, so two engines are never alive at once. Two profiles on the same engine with different launch flags (H3 and LTX-2.5) still switch. Starting when nothing is resident (first start, after idle release or failure) is not a switch. `switch_count` and `EngineEvent` (`start`/`stop`/`switch`, with switch duration) are reported by `/api/v2/info`.
- **Idle release.** In media mode, when no job has been queued or running for `idle_seconds` (`--idle-seconds`, default 600) the resident engine is stopped; the next request starts the engine its profile needs. Text-only resident mode keeps its engine resident, as before.
- **Cancel and deadlines.** Each media request has its own deadline (default 900 s, maximum 3600 s). Cancelling or expiring the running media job sets its cancel event and calls the engine's `interrupt()`; the next job waits for that interrupt to finish.
- **Failures.** A failed start leaves the supervisor `FAILED` and the job `engine_start_failed`. An engine out-of-memory error fails the job with `out_of_memory` and marks ComfyUI unhealthy; a lost interrupt on cancel or deadline also marks it unhealthy. The supervisor restarts an unhealthy engine right after that job ends, so the restart is not charged to the next job's run. A failed restart leaves the supervisor `FAILED`, and the next job's `ensure` starts a fresh engine.

### Engine profiles

An engine profile is server-side pinned JSON, `experiments/engine_profiles/<config_id>.json`, loaded by `media.profiles.load_catalog`. It pins the engine kind and revision (for ComfyUI also each custom node), every model file by repository, revision, filename, size and SHA-256, the launch flags, the graph template per kind, defaults (steps, fps) and limits, plus the licence identifier. The loader fails closed on any missing pin, unknown key or out-of-range limit.

| `config_id` | Kinds | Launch flags | Use |
| --- | --- | --- | --- |
| `h3-sulphur3-q3km-turbo8` | `t2v`, `extend` | `--cache-none` | MiniMax H3 (Sulphur-3) Q3_K_M with the 8-step turbo LoRA |
| `ltx25-distilled-q3kxl-flf` | `flf` | `--cache-none --reserve-vram 2` | LTX-2.5 distilled Q3_K_XL |
| `fake-t2v` | `t2v`, `extend`, `flf` | none | GPU-free fake engine for tests |

Media mode hashes every profile's model files at start-up (`ModelVerifier.warm`) before it reports ready, caching digests by path, size and mtime; a missing or mismatched file makes that profile's requests fail with `model_unavailable` before any engine starts.

### ComfyUI engine adapter

`ComfyUIEngine` implements the supervisor's `Engine` protocol (`start`/`ready`/`stop`) plus `run` and `interrupt`. It checks that the local ComfyUI install and custom nodes are at the pinned revisions, launches ComfyUI on loopback in its own process group with the profile's flags, and polls `/system_stats` within a start deadline. A run uploads input assets into ComfyUI's input folder, builds the node graph from the named template in `media/graphs/` (`h3_t2v`, `h3_extend`, `ltx25_flf`), submits `/prompt`, polls `/history` with a bounded interval and deadline, and copies the output video into the asset store. Graph building lives only in these templates, so model or node changes are fixed in one place. The install location, port, Python and models root are local flags, never request fields.

### Media contract and clients

`inference_lab/media_contract/` is the versioned contract (`CONTRACT_VERSION = 1`): `MediaGenerationRequest` (kinds `t2v`, `extend`, `flf`; `i2v`, `t2i`, `i2i` reserved), `AssetRef` (`sha256:<hex>` plus media type), `GuideClip`, `MediaGenerationResult` (output asset, size, frames, fps, duration, seed, evidence digest) and `ErrorEnvelope` with stable codes and a retryable flag. It uses only the standard library and imports nothing from serving.

The seam is `MediaClient` (`put_asset`, `submit`, `get`, `fetch_asset`) returning `MediaJob` (`status`, `cancel`, `wait` → result or `ErrorEnvelope`). Three adapters implement it, and `tests/media_client_behaviour.py` runs the same behaviour suite against them:

| Adapter | Where | Use |
| --- | --- | --- |
| `FakeMediaClient` | `media_contract/fake.py` | application tests: tiny fixed MP4, injectable error codes, no GPU |
| `LocalMediaClient` | `media/local_client.py` | in-process, submits through the real `AdmissionQueue`; backs the HTTP routes |
| `HttpMediaClient` | `media_contract/http_client.py` | applications calling a running server over loopback JSON |

The contract ships on its own as the `media-contract` distribution (`inference_lab/pyproject.toml` packages only `media_contract`); applications pin a tag:

```bash
pip install "git+https://github.com/DS-Jerry-in-Taiwan/modular-llm-serving@media-contract-v1.0.0#subdirectory=inference_lab"
```

The package major version equals `contract_version` (rules in `inference_lab/media_contract/README.md`). `video-studio`, a separate private application repository, consumes this package; segment planning, chaining, colour matching and merging live there, and serving never sees segments.

### Assets and evidence

`AssetStore` is one content-addressed directory outside the repository, by default `~/.cache/inference-lab/assets` (or `INFERENCE_LAB_ASSET_ROOT`), sharded by the first two hex characters with a JSON index entry per asset. `put` is idempotent by content; each asset is at most 64 MiB and one of `video/mp4`, `image/png`, `image/jpeg`, `audio/wav`. An optional total cap evicts least recently used assets and never evicts assets pinned by a non-terminal job. Every ComfyUI run (success or failure) writes one canonical `EvidenceManifest` locally (engine and model identities, graph digest, timings, sampled peak VRAM, peak host RSS, input assets, bounded error detail); the result carries its SHA-256 as `evidence_sha256`. Raw engine logs and paths stay in local evidence; clients see only bounded messages.

### Media HTTP interface

All routes are on the existing loopback server under `/api/v2/media`. The HTTP layer only converts JSON to and from contract types; failures are `ErrorEnvelope` JSON.

| Route | Contract |
| --- | --- |
| `POST /api/v2/media/assets` | raw bytes with a contract media type → 201 `AssetRef`; 413 too large, 415 unsupported type |
| `GET /api/v2/media/assets/ID` | asset bytes, or 404 `asset_not_found` |
| `POST /api/v2/media/jobs` | JSON `MediaGenerationRequest` → 202 `{request_id, status}`; 400/422/404/409/429/503 by error code |
| `GET /api/v2/media/jobs/ID` | status, plus result or error once terminal |
| `POST /api/v2/media/jobs/ID/cancel` | empty JSON object → 202 with `cancelled` |

Exposure is loopback only with no authentication, like the rest of the demo; network exposure needs a new ADR. Without `--media` the media routes answer `model_unavailable`.

### Verification

The unit suite drives the media seam through fakes (fake media engine, scriptable fake ComfyUI HTTP server, loopback HTTP) and needs no GPU. Real proof is the manual `scripts/media_gpu_smoke.py` (runbook: `INFERENCE_LAB.md`, "Media mode"): text → H3 `t2v` → H3 `extend` → text over HTTP, passing only with four completed jobs, exactly two engine switches and no out-of-memory; `--ltx-flf` adds one LTX-2.5 `flf` check. Its evidence is written under `~/.cache/inference-lab/media-smoke/`, outside the repository.

## V1 lab

The V1 CLI and cold demo perform bounded experiments: every job owns its own llama-server, and nothing in V1 coordinates GPU ownership across independent processes. Its per-job process lifecycle, request limits and in-memory history are described below. The old flat evaluation modules and `demo_web/` are removed; `demo.py` is an intentional public launcher, with implementation in `web/`.

### V1 dependency direction

```mermaid
flowchart TD
  CLI[__main__ → cli] --> E[evaluation tasks / baseline / comparison]
  CLI --> P[preflight]
  Launcher[demo launcher] --> HTTP[web.server]
  HTTP --> Jobs[web.jobs]
  E --> Runtime[runtime]
  Jobs --> Runtime
  E --> Core[config / acquisition / telemetry / artifacts]
  Jobs --> Core
  P --> Core
  Runtime --> Core
```

`config` validates immutable configuration. `artifacts` uses its schema version; `acquisition` uses artifact hashing; `runtime` uses acquisition, artifacts and telemetry. These shared modules have no evaluation or web imports. `preflight` owns diagnostic orchestration. The CLI can import evaluation; the web manager does not invoke task scoring or baseline comparisons for arbitrary prompts.

### V1 execution and ownership

A CLI baseline validates the dataset, allocates a unique run directory, verifies model and binary identities, captures source/environment identity in an exclusive pre-start manifest, and starts one owned llama-server process group. It requires observed GPU offload, runs one warmup and six cases twice, samples resources, then stops/reaps that process group before recording cleanup and measurement eligibility. Exact JSON scoring is automatic; summary/code quality remains pending until an independent review binds the exact run and repeated output hashes.

`runtime.LocalServer` owns startup, readiness polling, a hard watchdog, bounded non-stream HTTP, and process-group cleanup. Known readiness HTTP 503 is retried within the deadline. Other HTTP failures retain local raw-response evidence. The server binds loopback and uses one inference slot. Shutdown sends TERM then KILL when necessary, reaps the owned leader, and checks that no live owned group members remain. Other process groups are outside its ownership.

The demo verifies the model/runtime/GPU once at startup. A validated submission writes its manifest before reserving the active slot. One worker loads baseline and/or optimized variants sequentially; each gets a separate owned server, cancellation monitor, sampler and directory. The manager keeps the active reservation through cleanup. Cancellation interrupts the owned group, prevents the next variant, and publishes a terminal run after the cleanup attempt. Unconfirmed cleanup blocks subsequent submissions and retains the owned-server reference and active reservation for inspection.

Resource, raw-response, variant-receipt and final-receipt write errors converge to a terminal failed job; they cannot bypass ownership cleanup or leave variants loading/running. Writers are attempted independently where possible. If disk space or permissions prevent a receipt, in-memory state reports the failure; persistence cannot be promised on an unwritable filesystem. A final-receipt failure may leave successfully completed variant evidence alongside a failed job whose final persistence failed. Successful cleanup permits later jobs; unconfirmed cleanup does not.

```mermaid
sequenceDiagram
  participant Browser
  participant HTTP as web.server
  participant Jobs as web.jobs
  participant Owned as runtime.LocalServer
  Browser->>HTTP: POST /api/runs
  HTTP->>Jobs: validate and submit
  Jobs-->>Browser: 202 job ID
  Jobs->>Owned: start owned process group
  Browser->>HTTP: POST /api/runs/ID/cancel {}
  HTTP->>Jobs: set cancellation event
  Jobs->>Owned: interrupt group, stop and reap
  alt cleanup confirmed
    Jobs->>Jobs: terminal cancelled; release active slot
  else cleanup unconfirmed
    Jobs->>Jobs: terminal failed; retain ownership and block
  end
  Browser->>HTTP: GET /api/runs/ID
  HTTP-->>Browser: terminal state and cleanup result
```

### V1 interfaces

| Interface | Contract |
| --- | --- |
| `python -m inference_lab` | `preflight`, `acquire-model`, `smoke`, `suite`, `baseline`, `review`, `compare`; existing arguments remain stable. |
| `python -m inference_lab.demo` | Permanent launcher; binary/model/config/output paths and port are operator CLI inputs. |
| `GET /api/info` | Verification readiness, variants, examples, limits and busy status. |
| `POST /api/runs` | JSON `{prompt, max_tokens?, variants?}`; 202 with job ID, 400 invalid input, 409 busy, 503 verification/cleanup blocked, 500 evidence creation failure. |
| `GET /api/runs/ID`, `GET /api/history` | Current-process snapshots; returned data is copied from manager state. |
| `POST /api/runs/ID/cancel` | Empty JSON object; 202 cancellation requested or 404 unknown ID. Completion is observed by polling. |
| `/`, `/index.html`, `/app.js`, `/style.css` | Fixed static allowlist from `web/static`. |
| `GET /reference` | Latest converged V1 fixed benchmark report, separate from arbitrary live-prompt results. |
| `GET /api/reference` | Safe projection of the fixed V1 comparison: run IDs, measured request totals, sampled GPU peaks, per-case timing, quality scope and limitations; no local evidence paths. Reads only fixed result files with a 2 MiB limit each. Missing, malformed or oversized evidence returns HTTP 200 with `status: unavailable` and no fabricated metrics. |

HTTP accepts loopback Host authorities, including forwarded local ports and IPv6 loopback syntax. JSON POST Origin, when supplied, must match the Host authority and HTTP scheme. Duplicate Host/Origin, arbitrary hosts, transfer encoding and oversized bodies are rejected. The listener binds `127.0.0.1`; SSH forwarding exposes it on the user's own loopback port. It has no authentication or cross-process GPU lock.

Prompt limit is 1–3000 characters; output cap is 16–256 tokens, default 192. Variants pin the same model and differ only in 24 versus 40 GPU layers. Generation fixes temperature 0, seed 42 and `cache_prompt=false`. Each variant has a 600-second startup/runtime deadline, the job has a 1200-second bound, and non-stream requests have a maximum 120-second wall deadline. The demo does not accept user-supplied filesystem paths or runtime arguments over HTTP.

### V1 evidence and history

Models and runtime builds live outside the checkout under `~/.cache/inference-lab/`. Fresh raw experiment evidence lives in unique ignored directories under `docs/agent_context/inference-lab/`; the demo output root is configurable. Original manifests, sample JSON, raw responses, resource samples, server logs, final receipts and appended review sidecars are retained. JSON artifacts use exclusive creation. `progress.json` and derived reports are mutable views. No historical run is rewritten to claim a new source layout or measurement.

A baseline's source identity hashes its actual transitive local relative-import dependencies and package initializers, with paths relative to `inference_lab/`. It includes configuration, telemetry, artifact, acquisition, process and scoring code. Comparison/report and web code are outside that measurement dependency closure. Git commit and dirty status are also recorded. Old fingerprints remain bound to their original files; fresh post-convergence measurements use the new package paths. The comparator validates preserved source/dataset/model/runtime/protocol/hardware identity and exact evidence/review bindings before comparing only the declared GPU-layer change.

The demo retains only the latest 20 summaries in memory for the current process; restart clears browser-visible history. Immutable disk artifacts remain, but are not reconstructed into the HTTP history. Prompts and responses stay local. No cloud inference or credentials are part of this path.

### Measurement limits

Unit tests use fault injection and fake engines, including real owned process groups, but require separate real GPU runs for model compatibility and performance evidence. Non-stream TTFT is unavailable. Resource maxima are sampled every 0.25 seconds; GPU/device and host memory include competing workloads, while RSS covers only the owned server leader. Demo requests have no warmup; filesystem cache state is uncontrolled. Two repeated short cases per task illustrate variation, not statistical significance, long-context behavior, a production SLA or general agent quality. Completed execution and independent quality acceptance are separate outcomes.
