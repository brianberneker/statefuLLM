import asyncio
import threading
import time

import pytest
import torch

from statefullm.core import AxisVector, StateManifold, TelemetryFrame
from statefullm.engine import HFStateEngine
from statefullm.engine.hf_hooks import ResidualStreamHookContext, repetition_detected


class FakeTokenizer:
    def __call__(self, text, return_tensors="pt"):
        return {"input_ids": torch.tensor([[1 if "positive" in text else 2]])}

    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": torch.tensor([[1]]), "attention_mask": torch.ones(1, 1, dtype=torch.long)}

    def decode(self, tokens, **kwargs):
        return " ".join(str(int(token)) for token in tokens) + " "


class FakeLayer(torch.nn.Module):
    def forward(self, hidden):
        return (hidden,)


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 3)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(24).reshape(8, 3) / 10)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([FakeLayer()])
        self.config = type("Config", (), {"hidden_size": 3})()
        self.fail = False
        self.generate_finished = threading.Event()
        self.calls = []

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, use_cache=False):
        self.calls.append(use_cache)
        hidden = self.model.layers[0](self.embedding(input_ids))[0]
        return type("Output", (), {"logits": hidden})()

    def generate(self, input_ids, streamer, stopping_criteria, max_new_tokens, attention_mask, **kwargs):
        try:
            assert torch.equal(attention_mask, torch.ones_like(input_ids))
            if self.fail:
                raise RuntimeError("generation failed")
            streamer.put(input_ids)
            self(input_ids, use_cache=True)
            for idx in range(max_new_tokens):
                if stopping_criteria(input_ids, None):
                    break
                streamer.put(torch.tensor([3]))
                if idx + 1 < max_new_tokens:
                    self(torch.tensor([[3]]), use_cache=True)
            streamer.end()
        finally:
            self.generate_finished.set()


def runner():
    instance = HFStateEngine("fake", 0)
    instance._model = FakeModel().eval()
    instance._tokenizer = FakeTokenizer()
    return instance


def manifold():
    return StateManifold(model_id="fake", target_layer=0, axes=(AxisVector("x", 0, (1., 0., 0.), alpha=0.5),), state_coords=(0.5,))


def test_loader_defaults_freeze_and_safe_weights(monkeypatch):
    import transformers

    calls = {}
    fake = FakeModel()
    fake.model.layers = torch.nn.ModuleList([FakeLayer() for _ in range(5)])

    def tokenizer_load(name, **kwargs):
        calls["tokenizer"] = (name, kwargs)
        return FakeTokenizer()

    def model_load(name, **kwargs):
        calls["model"] = (name, kwargs)
        return fake

    monkeypatch.delenv("STATEFULLM_MODEL", raising=False)
    monkeypatch.delenv("STATEFULLM_LAYER_FRAC", raising=False)
    monkeypatch.delenv("STATEFULLM_LOAD_IN_4BIT", raising=False)
    monkeypatch.delenv("STATEFULLM_LOAD_IN_8BIT", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer_load)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", model_load)
    engine = HFStateEngine()
    assert not calls
    info = engine.model_info()
    assert info["target_layer"] == 3
    assert calls["model"] == (
        "Qwen/Qwen2.5-0.5B-Instruct", {"trust_remote_code": False, "use_safetensors": True}
    )
    assert calls["tokenizer"][1]["trust_remote_code"] is False
    assert not fake.training
    assert all(not parameter.requires_grad for parameter in fake.parameters())


def test_optional_quantization_and_conflicting_settings(monkeypatch):
    import transformers

    calls = {}
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: FakeTokenizer())
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", lambda **kwargs: kwargs)

    def load(*args, **kwargs):
        calls.update(kwargs)
        return FakeModel()

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.delenv("STATEFULLM_LOAD_IN_4BIT", raising=False)
    monkeypatch.setenv("STATEFULLM_LOAD_IN_8BIT", "1")
    HFStateEngine("fake", 0).model_info()
    assert calls["quantization_config"] == {"load_in_8bit": True}
    assert calls["device_map"] == "auto"
    monkeypatch.setenv("STATEFULLM_LOAD_IN_4BIT", "1")
    with pytest.raises(ValueError, match="cannot both"):
        HFStateEngine("fake", 0).model_info()


def test_hook_prefill_single_token_tuple_and_random_null():
    layer = FakeLayer()
    engine = runner()
    axes = (AxisVector("x", 0, (1., 0., 0.), alpha=2.),)
    hook = ResidualStreamHookContext(engine._model, 0, axes)
    handle = layer.register_forward_hook(hook)
    x = torch.tensor([[[0., 1., 0.]]])
    assert torch.equal(layer(x)[0], x)
    steered = layer(x)[0]
    assert steered[0, 0, 0] > 0
    assert torch.linalg.vector_norm(steered).item() == pytest.approx(1)
    assert hook.projections == [[0.]]
    handle.remove()
    hooks = [ResidualStreamHookContext(engine._model, 0, axes, control_mode="random_null", seed="seed") for _ in range(2)]
    outputs = []
    for random_hook in hooks:
        random_hook(layer, (), x)
        outputs.append(random_hook(layer, (), x))
    assert torch.equal(outputs[0], outputs[1])


def test_random_null_matches_composite_norm_for_nonorthogonal_axes():
    axes = (AxisVector("x", 0, (1., 0., 0.), alpha=2.), AxisVector("same", 0, (1., 0., 0.), alpha=-1.))
    hook = ResidualStreamHookContext(runner()._model, 0, axes, control_mode="random_null", seed="seed")
    hidden = torch.tensor([[[0., 4., 0.]]])
    assert torch.equal(hook(None, (), hidden), hidden)
    controlled = hook(None, (), hidden)
    assert torch.linalg.vector_norm(controlled).item() == pytest.approx(4)


def test_angular_mode_and_hook_context_cleanup():
    model = runner()._model
    axes = (AxisVector("x", 0, (1., 0., 0.), alpha=torch.pi / 2), AxisVector("y", 0, (0., 1., 0.)))
    hidden = torch.tensor([[[1., 0., 2.]]], dtype=torch.float16)
    with ResidualStreamHookContext(model, 0, axes, "angular_2d") as hook:
        assert torch.equal(model.model.layers[0](hidden)[0], hidden)
        rotated = model.model.layers[0](hidden)[0]
        assert torch.allclose(rotated.float(), torch.tensor([[[0., 1., 2.]]]), atol=1e-3)
        assert hook.projections == [[1., 0.]]
    assert not model.model.layers[0]._forward_hooks
    with pytest.raises(ValueError, match="two axes"):
        ResidualStreamHookContext(model, 0, axes[:1], "angular_2d")
    with ResidualStreamHookContext(model, 0, axes, "angular_2d", "random_null") as hook:
        model.model.layers[0](hidden)
        null_result = model.model.layers[0](hidden)[0]
        assert torch.linalg.vector_norm(null_result.float()).item() == pytest.approx(
            torch.linalg.vector_norm(hidden.float()).item(), abs=1e-3
        )
        assert hook.projections == [[1., 0.]]


def test_synthesis_captures_and_removes_hook():
    engine = runner()
    result = engine.synthesize_contrast("positive", "negative", 0)
    assert torch.allclose(result, torch.tensor([-1., -1., -1.]) / 3**0.5)
    assert not engine._model.model.layers[0]._forward_hooks
    with pytest.raises(ValueError):
        engine.synthesize_contrast("positive", "negative", 1)


def test_stream_telemetry_and_exception_cleanup():
    async def run():
        engine = runner()
        output = [value async for value in engine.stream_chat([{"role": "user", "content": "hi"}], manifold(), 0, 3)]
        assert all(isinstance(value, str) for value in output[:-1])
        frame = output[-1]
        assert isinstance(frame, TelemetryFrame)
        assert frame.token_count == 3
        assert len(frame.mean_projections) == 1
        assert frame.estimated_kl_nats is not None
        assert frame.estimated_kl_nats > 0
        assert not engine._model.model.layers[0]._forward_hooks
        one = [value async for value in engine.stream_chat([], manifold(), 0, 1)]
        assert one[-1].mean_projections == (0.,)
        assert one[-1].last_projections == (0.,)
        engine._model.fail = True
        with pytest.raises(RuntimeError, match="generation failed"):
            _ = [value async for value in engine.stream_chat([], manifold(), 0, 3)]
        assert not engine._model.model.layers[0]._forward_hooks
        assert engine._lock.acquire(blocking=False)
        engine._lock.release()

    asyncio.run(run())


def test_stream_close_stops_worker():
    async def run():
        engine = runner()
        stream = engine.stream_chat([], manifold(), 0, 100000)
        assert isinstance(await anext(stream), str)
        await stream.aclose()
        assert engine._model.generate_finished.is_set()
        assert not engine._model.model.layers[0]._forward_hooks
        assert engine._lock.acquire(blocking=False)
        engine._lock.release()

    asyncio.run(run())


def test_cancel_waiting_stream_joins_worker():
    async def run():
        engine = runner()
        started = threading.Event()

        def generate(input_ids, streamer, stopping_criteria, **kwargs):
            streamer.put(input_ids)
            started.set()
            while not stopping_criteria(input_ids, None):
                time.sleep(0.005)
            time.sleep(0.05)
            engine._model.generate_finished.set()

        engine._model.generate = generate
        stream = engine.stream_chat([], manifold(), 0, 100)
        task = asyncio.create_task(anext(stream))
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert engine._model.generate_finished.is_set()
        assert not engine._model.model.layers[0]._forward_hooks

    asyncio.run(run())


def test_repetition_requires_repeated_ngram():
    assert repetition_detected("one two three one two three one two three")
    assert not repetition_detected("one two three one two three")
    assert repetition_detected("one two three four one two three", max_occurrences=2)
    assert not repetition_detected("one two one two")
