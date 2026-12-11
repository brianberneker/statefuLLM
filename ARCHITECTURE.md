# statefuLLM architecture

## Functional Core, Imperative Shell

`core/` contains pure tensor operations and frozen dataclasses. No model hooks,
HTTP, I/O or mutable global state belongs there. `engine/` owns model execution
and hook lifetimes; `api/` owns operator state, locks and HTTP. Frozen snapshots
cross these boundaries so transitions are deterministic and replayable.

`InferenceEnginePort` is a runtime-checkable structural protocol exposing
`model_info()`, `synthesize_contrast(positive_prompt, negative_prompt, layer_idx)`
and async `stream_chat(messages, manifold, temperature, max_tokens,
control_mode)`. The stream yields text deltas followed by a `TelemetryFrame`.
This boundary allows a future NNsight-vLLM or custom GPUModelRunner backend
without moving effects into the functional core.

## Immutable contracts

- `AxisVector`: name, layer index, tuple-valued direction, alpha and contrast
  prompts.
- `StateManifold`: model ID, target layer, tuple of axes, state coordinates,
  steering mode, turn count, dirty-cache status and guardrail flags.
- `TelemetryFrame`: turn/token counts, mean/last projections, mean residual
  norm, estimated KL and repetition status.
- `OperatorCommand`: optional alpha updates and mode, reset and causal control.
- `GuardrailLimits`: norm ratio 0.25, coordinate cap 2.0, decay 0.15, somatic
  gain 0.10, collinearity threshold 0.15, KL ceiling 0.10 nats, repetition
  hysteresis limit 3 and dirty-cache coefficient delta 0.35.

Only trusted external configuration defines guardrails. Prompts and generated
text have no path to change limits or invoke state mutations.

## Mathematics

For decoder depth L and configured fraction f (default 0.60), the zero-based
target is floor(fL), within the model's valid layer range. Contrast capture
uses last-token residuals with no gradients:

```text
v = (h_positive - h_negative) / (||h_positive - h_negative||₂ + ε)
```

Degenerate contrasts are rejected. Modified Gram-Schmidt removes each existing
orthonormal basis component in sequence:

```text
u ← v
for b in B: u ← u - <u,b>b
reject if ||u||₂ < 0.15
b_new = u / ||u||₂
p = B h_last
```

For a composite shift Δ = Σ αᵢbᵢ, norm-clamped steering operates per token:

```text
Δ_c = Δ min(1, γ_max ||h||₂ / (||Δ||₂ + ε))
h' = (h + Δ_c) ||h||₂ / ||h + Δ_c||₂
```

Zero norms are handled safely. Computation uses suitable working precision;
norm equality is subject to final tensor dtype/rounding, not a bitwise promise.
The ratio is bounded by 0.25. In an orthonormal plane with coordinates
x = <h,b₁>, y = <h,b₂>, angular steering leaves the orthogonal complement alone:

```text
x' = cos(φ)x - sin(φ)y
y' = sin(φ)x + cos(φ)y
h' = h + (x'-x)b₁ + (y'-y)b₂
```

The random-null control substitutes a seeded random direction with the same
norm as the requested intervention before safety clamping, without modifying
the registered basis. Null writes use the bounded additive operator; comparisons
with angular writes therefore also differ in operator geometry. In angular mode
the first axis coefficient specifies the signed angle in radians.

The pure reducer applies homeostatic dynamics:

```text
s_next = clip((1-λ)s + η mean_projection + operator_delta, -s_max, s_max)
```

Decay must be at least 0.10 and below 1; gain is nonnegative and at most 0.15.
Reset zeros coordinates and coefficients and marks the cache dirty. Repetition
inhibits steering; a KL breach halves steering. Dirty-cache decisions compare
effective coefficient changes, not just incoming command values.

## GPU hooks and async execution

Supported decoder layouts are resolved at the engine boundary (including
`model.model.layers` and architecture fallbacks). Prefill has shape
`[batch,prompt_len,hidden]`; cached decode usually has `[batch,1,hidden]`.
First-call tracking distinguishes even a one-token prefill. Projections are
computed on the model device and only axis-sized readouts are transferred to
CPU, never the full residual stream during ordinary generation. Contrast
synthesis necessarily captures a direction-sized residual.

Writes are out-of-place and preserve tensor/tuple output structure. Hooks are
removed on success and exceptions. Model generation runs in a worker thread
feeding `TextIteratorStreamer`; asynchronous consumption uses
`asyncio.to_thread`. Cancellation requests generation stop and waits for worker
cleanup before releasing model ownership. Model operations are serialized;
read-only state snapshots need not wait for generation.

State and generation have separate coordination. Requests use immutable
snapshots; concurrent external mutations must not be overwritten by a stale
turn completion. Per-request overrides and causal baselines do not rewrite
persistent operator coefficients.

## KV hygiene

The PoC retains no cross-request KV cache: every turn re-prefills the supplied
message history. Therefore distinct modes, coefficients, bases and random
controls cannot share cached tensors. Synthesis is also passive and cache-local.
Large coefficient jumps, resets and circuit breakers expose `kv_cache_dirty`
as an observable clean-prefill requirement, not an in-place cache patch.

Prefill is probed passively by default. Decode is steered only when enabled.
A future cached backend must key caches by full steering signature and honor
dirty-cache invalidation; this conservative backend trades throughput for
predictable single-user interpretation.

## Guardrails and evidence

| Risk | Enforcement and recovery |
| --- | --- |
| Hyper-affective runaway | Bounded gain/decay/coordinates; `HOMEOSTATIC_CLAMP` |
| Residual norm explosion | GPU spherical projection or orthonormal rotation |
| Repetition/cache contamination | N-gram monitoring, `HYPERDIRECT_INHIBITION`, zero steering, clean cache |
| Fluency erosion | Neutral-text KL estimate; `KL_CEILING_BREACH`, halve steering |
| Autonomous agency creep | No generated-output executor or state-write tool path |
| Prompt hijacking | Fixed validated guardrails; passive prefill |
| Confabulated qualia | Unsteered/random-null controls and external self-report verification |

KL is a diagnostic estimate on neutral text, not a guarantee over every
generated token or a substitute for a full evaluation corpus. Repetition
monitoring is a heuristic. A `DECOUPLED_REPORT` conclusion requires independent
comparison between a specified self-report and measured state; the ordinary
chat stream cannot establish it automatically. Norm and projection telemetry
are geometric measurements, not labels for emotions or consciousness.

The browser renders untrusted text as text, not HTML. Bind unauthenticated
operator endpoints to loopback. Public serving needs authentication,
authorization, quotas and per-user state isolation outside this minimal PoC.

## Verification

CPU tests use synthetic tensors and fake engines/models: ActAdd and
Gram-Schmidt orthogonality/collinearity, huge-shift norm preservation, angular
complement invariance, deterministic null controls, reducer clamp/reset/
inhibition/cache transitions, prefill/decode hooks, cleanup, asynchronous
streaming and API contracts. These require no pretrained downloads.

Real-model behavioral separability, neutral-corpus KL, GPU latency, quantized
execution and 10+ turn coherence remain hardware-backed experiments. External
serving benchmarks motivated the eager-HF choice; they are not measurements
performed by this package.
