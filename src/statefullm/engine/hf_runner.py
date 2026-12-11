"""Lazy Hugging Face runner with serialized, cancellable streaming inference."""

from __future__ import annotations

import asyncio
import math
import os
import queue
import threading
from typing import TYPE_CHECKING, Any, AsyncIterator

if TYPE_CHECKING:
    import torch
    from statefullm.core import StateManifold, TelemetryFrame

from .hf_hooks import ResidualStreamHookContext, capture_layer, layer_at, repetition_detected, summarize_hook, transformer_layers


class HFStateEngine:
    """Load a frozen model lazily and serialize all operations on it."""

    def __init__(self, model_id: str | None = None, target_layer: int | None = None) -> None:
        self.model_id = model_id or os.environ.get("STATEFULLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        raw_fraction = os.environ.get("STATEFULLM_LAYER_FRAC", "0.60")
        try:
            self.layer_fraction = float(raw_fraction)
        except (TypeError, ValueError) as exc:
            raise ValueError("STATEFULLM_LAYER_FRAC must be a fraction") from exc
        if not math.isfinite(self.layer_fraction) or not 0 <= self.layer_fraction <= 1:
            raise ValueError("STATEFULLM_LAYER_FRAC must be between zero and one")
        if target_layer is not None and (not isinstance(target_layer, int) or isinstance(target_layer, bool) or target_layer < 0):
            raise ValueError("target layer must be non-negative")
        self.target_layer = target_layer
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    def _load_locked(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        import torch

        kwargs = {"trust_remote_code": False, "use_safetensors": True}
        use_4bit = os.environ.get("STATEFULLM_LOAD_IN_4BIT", "").lower() in ("1", "true", "yes")
        use_8bit = os.environ.get("STATEFULLM_LOAD_IN_8BIT", "").lower() in ("1", "true", "yes")
        if use_4bit and use_8bit:
            raise ValueError("4-bit and 8-bit quantization cannot both be enabled")
        if use_4bit or use_8bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                **({"load_in_4bit": True} if use_4bit else {"load_in_8bit": True})
            )
            kwargs["device_map"] = "auto"
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        if "quantization_config" not in kwargs and torch.cuda.is_available():
            model.to("cuda")
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        count = len(transformer_layers(model))
        if self.target_layer is None:
            self.target_layer = min(count - 1, math.floor(self.layer_fraction * count))
        layer_at(model, self.target_layer)
        self._model, self._tokenizer = model, tokenizer

    def model_info(self) -> dict[str, Any]:
        """Return metadata after loading and validating the model."""
        with self._lock:
            self._load_locked()
            return {
                "model_id": self.model_id,
                "target_layer": self.target_layer,
                "num_layers": len(transformer_layers(self._model)),
                "hidden_size": getattr(self._model.config, "hidden_size", None),
            }

    def _device(self) -> torch.device:
        try:
            return self._model.get_input_embeddings().weight.device
        except (AttributeError, StopIteration):
            return next(self._model.parameters()).device

    def _encode(self, prompt: str) -> dict[str, torch.Tensor]:
        encoded = self._tokenizer(prompt, return_tensors="pt")
        return {key: value.to(self._device()) for key, value in encoded.items()}

    def synthesize_contrast(self, positive_prompt: str, negative_prompt: str, layer_idx: int) -> torch.Tensor:
        """Capture a normalized difference of last-token residuals."""
        import torch
        from statefullm.core.math import compute_actadd_vector

        if not positive_prompt or not negative_prompt:
            raise ValueError("contrast prompts must not be empty")
        with self._lock:
            self._load_locked()
            layer_at(self._model, layer_idx)
            means = []
            with torch.inference_mode():
                for prompt in (positive_prompt, negative_prompt):
                    with capture_layer(self._model, layer_idx) as captured:
                        self._model(**self._encode(prompt), use_cache=False)
                    if not captured:
                        raise RuntimeError("model did not execute target layer")
                    means.append(captured[-1][:, -1, :].float().mean(dim=0))
            return compute_actadd_vector(means[0], means[1]).cpu()

    def _neutral_kl(self, manifold: StateManifold, mode: str) -> float | None:
        """KL on a fixed neutral prefix, or None when logits are unavailable."""
        import torch

        if mode not in ("steered", "random_null") or not manifold.axes or manifold.mode == "disabled":
            return None
        try:
            inputs = self._encode("The weather today is")
            baseline = self._model(**inputs, use_cache=False).logits[:, -1, :].float()
            hook = ResidualStreamHookContext(
                self._model, manifold.target_layer, manifold.axes,
                manifold.mode, mode, seed=self.model_id,
            )
            hook.first_call = False
            handle = layer_at(self._model, manifold.target_layer).register_forward_hook(hook)
            try:
                controlled = self._model(**inputs, use_cache=False).logits[:, -1, :].float()
            finally:
                handle.remove()
            log_p = torch.log_softmax(controlled, dim=-1)
            log_q = torch.log_softmax(baseline, dim=-1)
            kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item()
            return max(0.0, kl) if math.isfinite(kl) else None
        except (AttributeError, TypeError, NotImplementedError):
            return None

    async def stream_chat(
        self, messages: list[dict[str, str]], manifold: StateManifold, temperature: float,
        max_tokens: int, control_mode: str = "steered",
    ) -> AsyncIterator[str | TelemetryFrame]:
        """Stream text deltas followed by one measured telemetry frame."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        from statefullm.core import TelemetryFrame

        if control_mode not in ("steered", "unsteered", "random_null"):
            raise ValueError("unknown control_mode")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")

        # Loading is serialized as well and must not block the event loop.
        def ensure_loaded():
            with self._lock:
                self._load_locked()

        await asyncio.to_thread(ensure_loaded)
        if manifold.model_id and manifold.model_id != self.model_id:
            raise ValueError("manifold model_id does not match runner model")

        stop = threading.Event()
        errors = []
        result = {}

        class CancelCriteria(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop.is_set()

        class CountingStreamer(TextIteratorStreamer):
            count = 0
            prompt_seen = False

            def put(self, value):
                if self.prompt_seen:
                    self.count += value.numel()
                else:
                    self.prompt_seen = True
                super().put(value)

        streamer = CountingStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=0.1)

        def worker():
            acquired = False
            handle = None
            try:
                while not stop.is_set():
                    if self._lock.acquire(timeout=0.1):
                        acquired = True
                        break
                if not acquired or stop.is_set():
                    return
                layer = layer_at(self._model, manifold.target_layer)
                hook = ResidualStreamHookContext(
                    self._model, manifold.target_layer, manifold.axes,
                    manifold.mode, control_mode, seed=self.model_id,
                )
                with torch.inference_mode():
                    result["kl"] = self._neutral_kl(manifold, control_mode)
                    if stop.is_set():
                        return
                    tokens = self._tokenizer.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
                        return_dict=True,
                    )
                    if isinstance(tokens, torch.Tensor):
                        tokens = {"input_ids": tokens}
                    tokens = {key: value.to(self._device()) for key, value in tokens.items()}
                    handle = layer.register_forward_hook(hook)
                    result["hook"] = hook
                    kwargs = {
                        **tokens,
                        "streamer": streamer,
                        "max_new_tokens": max_tokens,
                        "use_cache": True,
                        "stopping_criteria": StoppingCriteriaList([CancelCriteria()]),
                        "do_sample": temperature > 0,
                    }
                    if temperature > 0:
                        kwargs["temperature"] = temperature
                    self._model.generate(**kwargs)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if handle is not None:
                    handle.remove()
                if acquired:
                    self._lock.release()
                # Also unblock the consumer if generate failed before ending the stream.
                try:
                    streamer.end()
                except BaseException as exc:
                    errors.append(exc)

        thread = threading.Thread(target=worker, name="statefullm-generation", daemon=True)
        thread.start()
        chunks = []
        try:
            while True:
                def read_next():
                    try:
                        return True, next(streamer)
                    except queue.Empty:
                        return thread.is_alive(), None
                    except StopIteration:
                        return False, None

                more, chunk = await asyncio.to_thread(read_next)
                if not more:
                    break
                if chunk:
                    chunks.append(chunk)
                    yield chunk
            await asyncio.to_thread(thread.join)
            if errors:
                raise errors[0]
            means, last, norm = summarize_hook(result["hook"])
            yield TelemetryFrame(
                turn_idx=manifold.turn_count,
                token_count=streamer.count,
                mean_projections=tuple(means),
                last_projections=tuple(last),
                residual_norm_mean=norm,
                estimated_kl_nats=result.get("kl"),
                repetition_detected=repetition_detected("".join(chunks)),
            )
        finally:
            stop.set()
            join_task = asyncio.create_task(asyncio.to_thread(thread.join))
            cancelled = False
            while not join_task.done():
                try:
                    await asyncio.shield(join_task)
                except asyncio.CancelledError:
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError
