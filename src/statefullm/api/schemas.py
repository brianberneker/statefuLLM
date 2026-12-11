"""Validated API request models."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ControlMode = Literal["steered", "unsteered", "random_null"]
SteeringMode = Literal["norm_clamp", "angular_2d", "disabled"]


class Message(BaseModel):
    """One text-only OpenAI chat message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class StatePatch(BaseModel):
    """Trusted operator update or isolated request override."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    alpha_updates: dict[str, float] | None = None
    reset_homeostasis: bool = False
    control_mode: ControlMode | None = None
    mode: SteeringMode | None = None


class ExtraBody(BaseModel):
    """OpenAI client extension payload."""

    model_config = ConfigDict(extra="allow")
    state_override: StatePatch | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_limits(cls, value: Any) -> Any:
        """Do not accept guardrail configuration in request bodies."""
        if isinstance(value, dict) and ({"limits", "guardrail_limits"} & value.keys()):
            raise ValueError("guardrail limits cannot be set by requests")
        return value


class ChatRequest(BaseModel):
    """OpenAI-compatible chat completion request."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=128, ge=1, le=8192)
    stream: bool = False
    telemetry: bool = True
    include_telemetry: bool = False
    state_override: StatePatch | None = None
    extra_body: ExtraBody | None = None
    control_mode: ControlMode | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_limits(cls, value: Any) -> Any:
        """Do not accept guardrail configuration in request bodies."""
        if isinstance(value, dict) and ({"limits", "guardrail_limits"} & value.keys()):
            raise ValueError("guardrail limits cannot be set by requests")
        return value


class SynthesisRequest(BaseModel):
    """Validated contrast prompts and optional target layer."""

    model_config = ConfigDict(extra="forbid")

    axis_name: str = Field(min_length=1, max_length=128)
    positive_prompt: str = Field(min_length=1, max_length=10000)
    negative_prompt: str = Field(min_length=1, max_length=10000)
    layer_idx: int | None = Field(default=None, ge=0)
