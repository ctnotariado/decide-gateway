"""Text and JSON inputs of POST /v1/decisions. Responses use the SDK's Decision."""

import json
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictStr,
    model_validator,
)


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


type LongText = Annotated[str, Field(max_length=10_485_760)]
type ShortText = Annotated[str, Field(max_length=1_048_576)]
type Content[T] = LongText | Annotated[list[T], Field(max_length=16_384)]


class Text(Schema):
    type: Literal["input_text"]
    text: LongText


class InputText(Text):
    # This server has only vLLM's automatic prefix caching.
    prompt_cache_breakpoint: None = None


class InputJSON(Schema):
    type: Literal["input_json"]
    data: dict[str, JsonValue] | list[dict[str, JsonValue]]

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        def count(value, depth=0):
            if not isinstance(value, (list, dict)):
                return 1
            if depth >= 32:
                raise ValueError("input_json exceeds 32 container levels")
            children = value.values() if isinstance(value, dict) else value
            return 1 + sum(count(child, depth + 1) for child in children)

        compact = json.dumps(
            self.data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        if count(self.data) > 10_000 or len(compact.encode()) > 256 * 1024:
            raise ValueError("input_json exceeds 10000 values or 256 KiB")
        return self


class OutputText(Schema):
    type: Literal["output_text"]
    text: LongText


class Refusal(Schema):
    type: Literal["refusal"]
    refusal: LongText


class Message(Schema):
    type: Literal["message"] = "message"


class UserMessage(Message):
    role: Literal["user"]
    content: Content[InputText | InputJSON]


class InstructionsMessage(Message):
    role: Literal["developer", "system"]
    content: Content[InputText]


class AssistantMessage(Message):
    role: Literal["assistant"]
    content: Content[OutputText | Refusal]
    phase: Literal["commentary", "final_answer"] | None = None


class ToolItem(Schema):
    call_id: str = Field(min_length=1, max_length=64)
    id: ShortText | None = None
    status: Literal["in_progress", "completed", "incomplete"] | None = None


class ToolCall(ToolItem):
    namespace: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,128}$")


class FunctionCall(ToolCall):
    type: Literal["function_call"]
    name: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,128}$")
    arguments: ShortText


class CustomToolCall(ToolCall):
    type: Literal["custom_tool_call"]
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    input: ShortText


class ToolOutput(ToolItem):
    type: Literal["function_call_output", "custom_tool_call_output"]
    output: Content[InputText]


type InputItem = (
    UserMessage
    | InstructionsMessage
    | AssistantMessage
    | FunctionCall
    | CustomToolCall
    | ToolOutput
)


class BaseQuestion(Schema):
    name: ShortText | None = None
    instructions: (
        ShortText
        | Annotated[list[Text | InputJSON], Field(min_length=1, max_length=16_384)]
    )


class Predicate(BaseQuestion):
    type: Literal["predicate"]


class Option(Schema):
    value: ShortText | bool
    description: ShortText | None = None


class Choice(BaseQuestion):
    type: Literal["choice"]
    choices: list[Option] = Field(min_length=2, max_length=255)

    @model_validator(mode="after")
    def unique_values(self) -> Self:
        if len({option.value for option in self.choices}) != len(self.choices):
            raise ValueError("Choice values must be unique")
        return self


class Level(Schema):
    label: ShortText
    description: ShortText | None = None


class Score(BaseQuestion):
    type: Literal["score"]
    levels: list[Level] = Field(min_length=2, max_length=10)


type Question = Choice | Predicate | Score


class CacheOptions(Schema):
    mode: Literal["implicit"] | None = None


class DecisionRequest(Schema):
    model: str = Field(min_length=1)
    input: LongText | Annotated[list[InputItem], Field(max_length=131_072)]
    questions: list[Annotated[Question, Field(discriminator="type")]] = Field(
        min_length=1, max_length=400
    )
    safety_identifier: str | None = Field(default=None, max_length=128)
    prompt_cache_key: None = None
    prompt_cache_options: CacheOptions | None = None

    @model_validator(mode="after")
    def check_calls(self) -> Self:
        if isinstance(self.input, list):
            calls = set()
            for item in self.input:
                if isinstance(item, ToolCall):
                    calls.add((item.type, item.call_id))
                elif isinstance(item, ToolOutput):
                    key = (item.type.removesuffix("_output"), item.call_id)
                    if key not in calls:
                        raise ValueError(
                            "Tool output requires a matching earlier call_id"
                        )
                    calls.remove(key)
        return self


class PredicateAnswer(Schema):
    name: str | None = None
    probability: float
    type: Literal["predicate"]


class ChoiceProbability(Schema):
    probability: float
    value: StrictStr | StrictBool


class ChoiceAnswer(Schema):
    choice: StrictStr | StrictBool
    confidence: float
    name: str | None = None
    probabilities: list[ChoiceProbability]
    type: Literal["choice"]


class ScoreProbability(Schema):
    label: str
    probability: float
    value: int


class ScoreAnswer(Schema):
    confidence: float
    name: str | None = None
    probabilities: list[ScoreProbability]
    score: float
    type: Literal["score"]


class RefusalAnswer(Schema):
    name: str | None = None
    type: Literal["refusal"]


type DecisionAnswer = Annotated[
    PredicateAnswer | ChoiceAnswer | ScoreAnswer | RefusalAnswer,
    Field(discriminator="type"),
]


class UsageInputTokensDetails(Schema):
    cache_write_tokens: int
    cached_tokens: int


class UsageOutputTokensDetails(Schema):
    reasoning_tokens: int


class DecisionUsage(Schema):
    input_tokens: int
    input_tokens_details: UsageInputTokensDetails
    output_tokens: int
    output_tokens_details: UsageOutputTokensDetails
    total_tokens: int


class Decision(Schema):
    answers: list[DecisionAnswer]
    model: str
    usage: DecisionUsage
