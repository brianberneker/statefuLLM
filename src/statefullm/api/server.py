"""OpenAI-compatible HTTP shell for an injected inference engine."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import aclosing, asynccontextmanager
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING
import uuid

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from statefullm.core import AxisVector, GuardrailLimits, OperatorCommand, StateManifold, TelemetryFrame, apply_operator_command, gram_schmidt_insert, step_state
from .schemas import ChatRequest, StatePatch, SynthesisRequest

if TYPE_CHECKING:
    from statefullm.engine import InferenceEnginePort


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _sse(data, event=None):
    return (f"event: {event}\n" if event else "") + f"data: {data}\n\n"


@asynccontextmanager
async def _close_if_supported(iterator):
    try:
        yield iterator
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()


def _model_id(info):
    return str(info.get("model_id") or info.get("id") or "statefullm")


def _state_view(manifold, history):
    result = asdict(manifold)
    result["coefficients"] = {axis.name: axis.alpha for axis in manifold.axes}
    result["history"] = list(history)
    return result


def _apply_operator(manifold, patch, limits):
    updates = patch.alpha_updates or {}
    axes = {axis.name: axis for axis in manifold.axes}
    for name, value in updates.items():
        if name not in axes:
            raise ValueError(f"unknown axis: {name}")
        if not math.isfinite(value):
            raise ValueError("coefficients must be finite")
    if patch.mode == "angular_2d" and len(axes) != 2:
        raise ValueError("angular_2d requires exactly two axes")
    cmd = OperatorCommand(alpha_updates=updates or None, mode=patch.mode, reset_homeostasis=patch.reset_homeostasis)
    return apply_operator_command(manifold, cmd, limits)


def create_app(engine: InferenceEnginePort | None = None) -> FastAPI:
    """Create the API; injected engines enable model-free tests."""
    if engine is None:
        from statefullm.engine import HFStateEngine
        engine = HFStateEngine()

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = engine
        app.state.state_lock = asyncio.Lock()
        app.state.generation_lock = asyncio.Lock()
        app.state.info = await asyncio.to_thread(engine.model_info)
        app.state.manifold = StateManifold(model_id=_model_id(app.state.info), target_layer=int(app.state.info.get("target_layer", 0)))
        app.state.limits = GuardrailLimits()
        app.state.history = deque(maxlen=100)
        app.state.revision = 0
        yield

    app = FastAPI(title="statefuLLM", lifespan=lifespan)

    def view():
        return _state_view(app.state.manifold, app.state.history)

    @app.get("/")
    async def index() -> FileResponse:
        """Serve the local testbench."""
        return FileResponse(Path(__file__).parent.parent / "ui" / "index.html")

    @app.get("/v1/models")
    async def models() -> dict:
        """List the loaded model and engine-registered profiles."""
        info = app.state.info
        ids = [_model_id(info)]
        for profile in info.get("profiles") or []:
            profile_id = profile if isinstance(profile, str) else profile.get("id")
            if profile_id and profile_id not in ids:
                ids.append(profile_id)
        return {"object": "list", "data": [{"id": item, "object": "model", "created": 0, "owned_by": "statefullm"} for item in ids]}

    @app.get("/v1/state")
    async def get_state() -> dict:
        """Read a consistent operator state snapshot."""
        async with app.state.state_lock:
            return view()

    @app.post("/v1/state/steer")
    async def steer(patch: StatePatch) -> dict:
        """Apply a trusted external operator command."""
        if patch.control_mode is not None:
            raise HTTPException(422, "control_mode is a per-request chat control")
        async with app.state.state_lock:
            try:
                app.state.manifold = _apply_operator(app.state.manifold, patch, app.state.limits)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            app.state.revision += 1
            return view()

    @app.post("/v1/state/synthesize")
    async def synthesize(body: SynthesisRequest) -> dict:
        """Create and register an orthogonal contrast axis."""
        name, positive, negative = body.axis_name.strip(), body.positive_prompt.strip(), body.negative_prompt.strip()
        if not name or not positive or not negative or positive == negative:
            raise HTTPException(422, "name and distinct non-empty prompts are required")
        layer = body.layer_idx if body.layer_idx is not None else app.state.manifold.target_layer
        count = app.state.info.get("num_layers")
        if count is not None and layer >= int(count):
            raise HTTPException(422, "layer index is out of range")
        async with app.state.generation_lock:
            async with app.state.state_lock:
                if any(axis.name == name for axis in app.state.manifold.axes):
                    raise HTTPException(409, "axis already exists")
                if app.state.manifold.axes and layer != app.state.manifold.target_layer:
                    raise HTTPException(422, "all axes must use the same layer")
                if app.state.manifold.mode == "angular_2d" and len(app.state.manifold.axes) >= 2:
                    raise HTTPException(409, "change mode before adding another axis")
            try:
                try:
                    vector = await asyncio.to_thread(engine.synthesize_contrast, positive, negative, layer)
                except (ValueError, TypeError, IndexError) as exc:
                    raise HTTPException(422, "axis synthesis rejected the input") from exc
                except Exception as exc:
                    raise HTTPException(500, "axis synthesis failed") from exc
                if not isinstance(vector, torch.Tensor) or vector.ndim != 1:
                    raise ValueError("engine returned an invalid axis")
                vector = vector.detach().to(device="cpu", dtype=torch.float32)
                hidden_size = app.state.info.get("hidden_size")
                if hidden_size is not None and vector.numel() != int(hidden_size):
                    raise ValueError("axis dimension does not match model hidden size")
                if not torch.isfinite(vector).all().item() or vector.norm().item() <= 1e-8:
                    raise ValueError("contrast vector must be finite and nonzero")
                async with app.state.state_lock:
                    manifold = app.state.manifold
                    if manifold.mode == "angular_2d" and len(manifold.axes) >= 2:
                        raise HTTPException(409, "change mode before adding another axis")
                    basis = torch.stack([torch.tensor(axis.vector, dtype=vector.dtype) for axis in manifold.axes]) if manifold.axes else torch.empty((0, vector.numel()), dtype=vector.dtype)
                    basis, _ = gram_schmidt_insert(basis, vector / vector.norm(), collinearity_threshold=app.state.limits.collinearity_threshold)
                    axis = AxisVector(name=name, layer_idx=layer, vector=tuple(basis[-1].tolist()), positive_prompt=positive, negative_prompt=negative)
                    app.state.manifold = replace(manifold, target_layer=layer, axes=(*manifold.axes, axis), state_coords=(*manifold.state_coords, 0.0), kv_cache_dirty=True)
                    app.state.revision += 1
                    return view()
            except HTTPException:
                raise
            except (ValueError, TypeError, IndexError) as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:
                raise HTTPException(500, "axis synthesis failed") from exc

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest):
        """Generate an OpenAI-style completion, optionally as SSE."""
        info = app.state.info
        supported = {_model_id(info)}
        for profile in info.get("profiles") or []:
            supported.add(profile if isinstance(profile, str) else profile.get("id"))
        if body.model and body.model not in supported:
            raise HTTPException(404, "model not found")
        nested = body.extra_body.state_override if body.extra_body else None
        if nested is not None and body.state_override is not None:
            raise HTTPException(422, "specify state_override only once")
        override = body.state_override or nested
        control_mode = body.control_mode or (override.control_mode if override else None) or "steered"
        async with app.state.state_lock:
            manifold = app.state.manifold
            revision = app.state.revision
            if override is not None:
                try:
                    manifold = _apply_operator(manifold, override, app.state.limits)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
        request_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        model = body.model or _model_id(info)
        messages = [m.model_dump() for m in body.messages]

        def chunk(delta, finish=None):
            return {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        async def generate():
            async with app.state.generation_lock:
                async with _close_if_supported(engine.stream_chat(messages, manifold, body.temperature, body.max_tokens, control_mode)) as iterator:
                    async for item in iterator:
                        if not isinstance(item, (str, TelemetryFrame)):
                            raise TypeError("engine returned an unexpected generation item")
                        yield item

        async def finish(frame):
            async with app.state.state_lock:
                current = replace(manifold, kv_cache_dirty=False)
                if frame is not None and control_mode == "steered":
                    current = step_state(current, frame, OperatorCommand(), app.state.limits)
                    if override is None and app.state.revision == revision:
                        app.state.manifold = current
                        app.state.revision += 1
                envelope = asdict(frame) if frame is not None else {}
                envelope.update(guardrail_flags=list(current.guardrail_flags), kv_cache_dirty=current.kv_cache_dirty, axis_names=[axis.name for axis in manifold.axes], mode=manifold.mode, control_mode=control_mode)
                if frame is not None:
                    app.state.history.append(envelope)
                return envelope

        if body.stream:
            async def stream():
                frame = None
                try:
                    yield _sse(_json(chunk({"role": "assistant"})))
                    async with aclosing(generate()) as iterator:
                        async for item in iterator:
                            if isinstance(item, str):
                                yield _sse(_json(chunk({"content": item})))
                            else:
                                frame = item
                    envelope = await finish(frame)
                    yield _sse(_json(chunk({}, "stop")))
                    if frame is not None and (body.telemetry or body.include_telemetry):
                        yield _sse(_json(envelope), "x_statefullm_telemetry")
                except Exception:
                    yield _sse(_json({"error": {"message": "generation failed", "type": "server_error"}}), "error")
                yield _sse("[DONE]")
            return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        text, frame = [], None
        try:
            async with aclosing(generate()) as iterator:
                async for item in iterator:
                    if isinstance(item, str):
                        text.append(item)
                    else:
                        frame = item
            envelope = await finish(frame)
        except Exception as exc:
            raise HTTPException(500, "generation failed") from exc
        result = {"id": request_id, "object": "chat.completion", "created": created, "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text)}, "finish_reason": "stop"}]}
        if frame is not None:
            result["telemetry"] = envelope
        return result

    return app
