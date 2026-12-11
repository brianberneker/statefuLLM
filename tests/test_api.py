import asyncio
import json
import threading

import pytest
import torch
from fastapi.testclient import TestClient

from statefullm.api.schemas import ChatRequest
from statefullm.api.server import create_app
from statefullm.core import TelemetryFrame


class FakeEngine:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.synth_started = threading.Event()
        self.synth_release = threading.Event()
        self.block = False
        self.block_synth = False
        self.seen = []
        self.repetition = False
        self.fail = False
        self.closed = threading.Event()

    def model_info(self):
        return {"model_id": "fake", "target_layer": 1, "num_layers": 3, "hidden_size": 3}

    def synthesize_contrast(self, positive_prompt, negative_prompt, layer_idx):
        if self.block_synth:
            self.synth_started.set()
            self.synth_release.wait(3)
        if positive_prompt == "bad":
            raise ValueError("invalid input")
        return {"first": torch.tensor([1., 0., 0.]), "second": torch.tensor([1., 1., 0.]), "same": torch.tensor([1., 0., 0.])}[positive_prompt]

    async def stream_chat(self, messages, manifold, temperature, max_tokens, control_mode="steered"):
        if self.fail:
            raise RuntimeError("internal detail")
        try:
            self.seen.append((manifold, control_mode))
            self.started.set()
            while self.block and not self.release.is_set():
                await asyncio.sleep(.01)
            yield "Hello "
            yield "🌍"
            yield TelemetryFrame(turn_idx=manifold.turn_count, token_count=2, mean_projections=(1.,) * len(manifold.axes), repetition_detected=self.repetition)
        finally:
            self.closed.set()


@pytest.fixture
def api():
    engine = FakeEngine()
    with TestClient(create_app(engine)) as client:
        yield client, engine


def synth(client, name, positive="first", layer=1):
    return client.post("/v1/state/synthesize", json={"axis_name": name, "positive_prompt": positive, "negative_prompt": "opposite", "layer_idx": layer})


def chat(client, **extra):
    return client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], **extra})


def test_synthesis_and_operator_validation(api):
    client, _ = api
    assert synth(client, "a").status_code == 200
    response = synth(client, "b", "second")
    assert response.status_code == 200
    axes = response.json()["axes"]
    assert axes[0]["vector"] == pytest.approx([1, 0, 0])
    assert axes[1]["vector"] == pytest.approx([0, 1, 0])
    assert synth(client, "c", "same").status_code == 422
    assert synth(client, "a").status_code == 409
    assert synth(client, "d", layer=3).status_code == 422
    assert synth(client, "d", layer=2).status_code == 422
    updated = client.post("/v1/state/steer", json={"alpha_updates": {"a": 1.5}}).json()
    assert updated["coefficients"]["a"] == 1.5
    assert updated["turn_count"] == 0
    assert updated["state_coords"] == [1.5, 0]
    capped = client.post("/v1/state/steer", json={"alpha_updates": {"a": 2.1}}).json()
    assert capped["coefficients"]["a"] == 2
    assert "HOMEOSTATIC_CLAMP" in capped["guardrail_flags"]
    assert client.post("/v1/state/steer", json={"alpha_updates": {"missing": 0}}).status_code == 422
    assert client.post("/v1/state/steer", json={"guardrail_limits": {"max_state_coord": 99}}).status_code == 422
    reset = client.post("/v1/state/steer", json={"reset_homeostasis": True}).json()
    assert reset["coefficients"]["a"] == 0 and reset["state_coords"] == [0, 0]


def test_chat_stream_and_isolated_overrides(api):
    client, engine = api
    synth(client, "a")
    client.post("/v1/state/steer", json={"alpha_updates": {"a": .25}})
    response = chat(client, extra_body={"state_override": {"alpha_updates": {"a": .8}, "control_mode": "unsteered"}})
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello 🌍"
    assert response.json()["telemetry"]["token_count"] == 2
    assert engine.seen[-1][0].axes[0].alpha == .8
    assert engine.seen[-1][1] == "unsteered"
    state = client.get("/v1/state").json()
    assert state["coefficients"]["a"] == .25 and state["turn_count"] == 0
    response = chat(client, stream=True, state_override={"alpha_updates": {"a": -.5}})
    events = response.text.split("\n\n")
    chunks = [json.loads(e[6:]) for e in events if e.startswith("data: {")]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "Hello 🌍"
    assert "event: x_statefullm_telemetry\n" in response.text
    assert response.text.endswith("data: [DONE]\n\n")
    assert client.get("/v1/state").json()["coefficients"]["a"] == .25
    assert chat(client, model="other").status_code == 404
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == ["fake"]


def test_telemetry_drives_state_only_for_steered_chat(api):
    client, _ = api
    synth(client, "a")
    assert chat(client, control_mode="unsteered").status_code == 200
    assert client.get("/v1/state").json()["turn_count"] == 0
    assert chat(client).status_code == 200
    state = client.get("/v1/state").json()
    assert state["turn_count"] == 1
    assert state["state_coords"][0] > 0
    assert state["kv_cache_dirty"] is False
    assert len(state["history"]) == 2
    assert state["history"][-1]["axis_names"] == ["a"]
    assert state["history"][-1]["control_mode"] == "steered"


def test_state_responsive_and_mutation_not_overwritten(api):
    client, engine = api
    synth(client, "a")
    engine.block = True
    result = []
    thread = threading.Thread(target=lambda: result.append(chat(client)))
    thread.start()
    try:
        assert engine.started.wait(2)
        assert client.get("/v1/state").status_code == 200
        assert client.post("/v1/state/steer", json={"alpha_updates": {"a": .75}}).status_code == 200
    finally:
        engine.release.set()
        thread.join(timeout=3)
    assert not thread.is_alive() and result[0].status_code == 200
    state = client.get("/v1/state").json()
    assert state["coefficients"]["a"] == .75 and state["turn_count"] == 0


def test_state_responsive_during_synthesis(api):
    client, engine = api
    engine.block_synth = True
    result = []
    thread = threading.Thread(target=lambda: result.append(synth(client, "a")))
    thread.start()
    try:
        assert engine.synth_started.wait(2)
        assert client.get("/v1/state").json()["axes"] == []
        assert client.post("/v1/state/steer", json={"mode": "disabled"}).status_code == 200
    finally:
        engine.synth_release.set()
        thread.join(timeout=3)
    assert not thread.is_alive() and result[0].status_code == 200
    assert client.get("/v1/state").json()["mode"] == "disabled"


def test_validation_and_failures(api):
    client, engine = api
    assert client.post("/v1/chat/completions", json={"messages": [], "temperature": -1}).status_code == 422
    assert chat(client, state_override={"alpha_updates": {"unknown": 1}}).status_code == 422
    assert synth(client, "bad", "bad").status_code == 422
    assert client.post("/v1/state/steer", json={"mode": "angular_2d"}).status_code == 422
    engine.fail = True
    assert chat(client).status_code == 500
    response = chat(client, stream=True)
    assert "internal detail" not in response.text
    assert 'event: error\n' in response.text and response.text.endswith("data: [DONE]\n\n")


def test_angular_mode_requires_exactly_two_axes(api):
    client, _ = api
    synth(client, "a")
    synth(client, "b", "second")
    assert client.post("/v1/state/steer", json={"mode": "angular_2d"}).status_code == 200
    assert synth(client, "c", "first").status_code == 409
    assert client.post("/v1/state/steer", json={"mode": "norm_clamp"}).status_code == 200


def test_guardrail_inhibits_next_turn(api):
    client, engine = api
    synth(client, "a")
    client.post("/v1/state/steer", json={"alpha_updates": {"a": 1}})
    engine.repetition = True
    assert chat(client).status_code == 200
    state = client.get("/v1/state").json()
    assert state["coefficients"]["a"] == 0
    assert state["state_coords"] == [0]
    assert "HYPERDIRECT_INHIBITION" in state["guardrail_flags"]
    assert chat(client).status_code == 200
    assert engine.seen[-1][0].axes[0].alpha == 0
    assert engine.seen[-1][0].state_coords == (0,)


def test_override_reports_local_guardrail_without_global_mutation(api):
    client, engine = api
    synth(client, "a")
    client.post("/v1/state/steer", json={"alpha_updates": {"a": 1}})
    engine.repetition = True
    response = chat(client, state_override={"alpha_updates": {"a": .5}})
    assert "HYPERDIRECT_INHIBITION" in response.json()["telemetry"]["guardrail_flags"]
    state = client.get("/v1/state").json()
    assert state["coefficients"]["a"] == 1
    assert "HYPERDIRECT_INHIBITION" not in state["guardrail_flags"]


def test_history_is_bounded_and_stream_telemetry_optional(api):
    client, _ = api
    for _ in range(102):
        assert chat(client, control_mode="unsteered").status_code == 200
    assert len(client.get("/v1/state").json()["history"]) == 100
    response = chat(client, stream=True, telemetry=False)
    assert "x_statefullm_telemetry" not in response.text


def test_stream_close_cleans_up_engine_and_generation_lock():
    async def run():
        engine = FakeEngine()
        app = create_app(engine)
        async with app.router.lifespan_context(app):
            route = next(route for route in app.routes if getattr(route, "path", "") == "/v1/chat/completions")
            state_route = next(route for route in app.routes if getattr(route, "path", "") == "/v1/state")
            response = await route.endpoint(ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=True))
            await anext(response.body_iterator)
            await anext(response.body_iterator)
            assert (await asyncio.wait_for(state_route.endpoint(), 1))["turn_count"] == 0
            await response.body_iterator.aclose()
            assert engine.closed.is_set()
            assert not app.state.generation_lock.locked()
    asyncio.run(run())
