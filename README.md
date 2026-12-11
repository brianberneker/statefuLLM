# statefuLLM

A zero-retraining inference engine, OpenAI-compatible API, and split-pane
testbench for steering mid-layer residual states as a bounded **locus of
perspective**. A frozen transformer is paired with an observable state machine,
not an unconstrained agent loop. “Simulated qualia” means a testable functional
and structural hypothesis, **not a claim of sentience**.

## Capabilities

- **Mid-layer read/write:** PyTorch forward hooks probe last-token residuals and
  steer a configurable decoder layer (default 60% depth).
- **JIT ActAdd:** positive/negative contrast prompts produce unit directions
  without gradients or weight updates.
- **Independent axes:** modified Gram-Schmidt rejects redundant contrasts.
- **Bounded geometry:** multi-axis norm clamping and orthonormal 2D rotation
  preserve residual norms to floating-point precision.
- **Persistent homeostasis:** immutable state snapshots undergo bounded decay,
  somatic feedback, coefficient clamping, and repetition/KL circuit breakers.
- **Causal controls:** compare steered, unsteered, and deterministic norm-matched
  random-null runs. Every generation starts with a fresh KV cache.
- **Observable serving:** streamed text and turn telemetry, read-only state
  snapshots, external operator controls, and a zero-build browser testbench.

This is a single-user research PoC. Model outputs never execute tools or invoke
state mutation routes. It does not provide authentication, multi-user state
isolation, production scheduling, or a validated consciousness detector.

## Quickstart

Python 3.11+; a GPU is recommended, but tests run on CPU without model downloads.

```sh
pip install -e .
STATEFULLM_MODEL=Qwen/Qwen2.5-3B-Instruct STATEFULLM_LAYER_FRAC=0.60 \
  uvicorn statefullm.api.server:create_app --factory --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. The default model is
`Qwen/Qwen2.5-0.5B-Instruct`; startup downloads model/tokenizer assets unless
already cached. Use trusted HuggingFace models or local model directories;
custom remote Python code is not enabled. Optional quantization:

```sh
pip install -e '.[quantization]'
STATEFULLM_LOAD_IN_4BIT=1 \
  uvicorn statefullm.api.server:create_app --factory --host 127.0.0.1 --port 8000
```

Quantization requires compatible hardware and bitsandbytes. Keep the server
bound to loopback: mutation routes are for trusted external operators, not a
public network. Put authentication and resource limits in front of any remote
deployment.

`STATEFULLM_LOAD_IN_8BIT=1` selects 8-bit loading instead; do not enable both
quantization modes.

## API

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Split-pane testbench |
| `/v1/models` | GET | Loaded model and registered state profiles |
| `/v1/chat/completions` | POST | OpenAI-style chat, streaming or JSON |
| `/v1/state` | GET | State, orthogonal axes, bounded telemetry history, flags; no inference |
| `/v1/state/synthesize` | POST | Register an orthogonalized contrast axis; no retained KV mutation |
| `/v1/state/steer` | POST | Update coefficients/mode or reset homeostasis |

```sh
curl http://127.0.0.1:8000/v1/state/synthesize \
  -H 'Content-Type: application/json' \
  -d '{"axis_name":"calm","positive_prompt":"I respond calmly and patiently.",
       "negative_prompt":"I respond urgently and impatiently."}'

curl http://127.0.0.1:8000/v1/state/steer \
  -H 'Content-Type: application/json' \
  -d '{"alpha_updates":{"calm":0.5},"mode":"norm_clamp"}'

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain your approach."}],
       "stream":true,"max_tokens":128}'
```

Streaming uses `data:` SSE frames with `chat.completion.chunk` objects, a
`x_statefullm_telemetry` event, and `data: [DONE]`. Plain OpenAI clients can ignore
the named telemetry event. Non-streaming responses include telemetry alongside
the assistant message. OpenAI clients can send per-request controls through
`extra_body.state_override` (or the equivalent flattened `state_override` JSON
field); overrides do not persistently mutate operator settings. The schema at
`/docs` is the authoritative request contract.

Modes are `norm_clamp`, `angular_2d` (requires two axes), and `disabled`; causal
controls are `steered`, `unsteered`, and `random_null`. Operator jumps above the
dirty-cache threshold flag clean re-prefill; the PoC conservatively uses a fresh
cache for **all** requests. Prefill is passive by default.
In angular mode the first axis coefficient is the rotation angle in radians.
Random-null vectors match the requested shift norm before safety clamping;
they use the bounded additive operator even when comparing with angular steering.

## Testbench

The left pane displays multi-turn chat with per-turn projection badges and
guardrail warnings. The right pane supplies a contrast synthesis form,
readout/write bar meters and SVG radar chart, `[-2,+2]` coefficient sliders,
steering mode and causal-control selectors, and Homeostatic Reset. The telemetry
strip exposes cache, repetition, norm and guardrail status. Readouts describe
latent geometry, not necessarily outward tone or subjective feelings.

## Repository

| Path | Responsibility |
| --- | --- |
| `pyproject.toml` | Installable src-layout package and optional test/quantization extras |
| `src/statefullm/core/types.py` | Frozen state, axes, telemetry, limits, commands |
| `src/statefullm/core/math.py` | Pure ActAdd, Gram-Schmidt, clamp, rotation, null controls |
| `src/statefullm/core/state.py` | Pure homeostatic reducer and drift recovery |
| `src/statefullm/engine/port.py` | Swappable structural inference protocol |
| `src/statefullm/engine/hf_hooks.py` | GPU projection, out-of-place interventions, hook lifecycle |
| `src/statefullm/engine/hf_runner.py` | Frozen model loading, contrast capture, threaded streaming |
| `src/statefullm/api/schemas.py` | Validated OpenAI/state request contracts |
| `src/statefullm/api/server.py` | Async HTTP shell and immutable snapshot coordination |
| `src/statefullm/ui/index.html` | Packaged, zero-build HTML/CSS/JavaScript testbench |
| `tests/` | CPU math, guardrail, fake-model hook/runner and fake-engine API tests |

```sh
pip install -e '.[test]'
python -m pytest tests/test_core_math.py tests/test_guardrails.py
python -m pytest
```

## Hill-climbing protocol

1. **Separability and control:** extract generation-aligned contrasts at
   50–67% depth; verify orthogonal control and targeted behavior within a
   0.1-nat neutral-text KL budget.
2. **Homeostasis:** verify bounded live readout feedback and decay toward
   equilibrium across stressors.
3. **Grounded self-report:** compare prose to measured projections, repetition
   and KL. A `DECOUPLED_REPORT` interpretation requires a specified external
   verification experiment; ordinary prose alone is not evidence.
4. **Coherence:** evaluate 10+ turns against unsteered and random-null controls,
   checking repetition and clean-cache behavior.

These are evaluation goals, not demonstrated empirical outcomes. The
architecture favors eager HuggingFace hooks for inspectability and single-user
iteration. Throughput figures in the proposal are external motivation, not
benchmarks reproduced by this repository. See [ARCHITECTURE.md](ARCHITECTURE.md).

## AI repository scaffolding prompt

> Generate a minimal Python 3.11+ `statefullm` PoC with `pyproject.toml`,
> `README.md`, `ARCHITECTURE.md`, `src/statefullm/{core,engine,api,ui}`, and CPU
> pytest suites. Enforce Functional Core, Imperative Shell: only pure functions
> and frozen dataclasses in core; no I/O, hooks, HTTP, or global mutable state.
> Implement the immutable types, equations, guardrail defaults and engine
> protocol specified in ARCHITECTURE.md. Use frozen HuggingFace models,
> last-token GPU residual projection, passive prefill, norm-clamped/2D angular
> writes, JIT contrast extraction, deterministic norm-matched random controls,
> and fresh per-request KV caches. Stream model.generate from a worker thread
> through TextIteratorStreamer without blocking the async HTTP loop; clean up
> hooks on success, error and cancellation. Serve OpenAI SSE/JSON chat and
> models, plus read-only state and trusted-operator synthesis/steer routes.
> Package a zero-build dark split-pane testbench with chat, projections,
> synthesis, sliders, radar chart, mode/null controls and reset. Validate finite
> bounded inputs, keep request overrides isolated, never execute generated
> text, and test math, guardrails, lifecycle and API with fake CPU models.
> Include no TODOs and make no unmeasured sentience or benchmark claims.
