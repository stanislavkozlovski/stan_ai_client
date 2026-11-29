from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Generic, Literal, Mapping, TypeVar

ClaudeEffort = Literal["low", "medium", "high", "xhigh", "max"]
CodexReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh", "max", "ultra"]
GrokEffort = Literal["low", "medium", "high", "xhigh", "max"]
AntigravityEffort = Literal["low", "medium", "high", "xhigh", "max"]

# Backward-compatible aliases. New code should use the provider-specific names.
Effort = ClaudeEffort
ReasoningEffort = CodexReasoningEffort
PermissionMode = Literal[
    "acceptEdits",
    "bypassPermissions",
    "default",
    "dontAsk",
    "plan",
    "auto",
]
CodexPermissionMode = Literal["default", "bypassPermissions", "auto"]
GrokPermissionMode = PermissionMode
AntigravityPermissionMode = Literal[
    "default",
    "acceptEdits",
    "plan",
    "auto",
    "bypassPermissions",
]
InputMode = Literal["stdin", "argv"]
UsageScope = Literal["invocation", "cumulative", "unknown"]
TStructured = TypeVar("TStructured")


def _first_present(data: Mapping[str, Any], *keys: str) -> Any | None:
    for key in keys:
        if key in data:
            return data[key]
    return None


@dataclass(frozen=True)
class RunOptions:
    cwd: str | Path | None = None
    model: str | None = None
    effort: ClaudeEffort | None = None
    timeout_seconds: float | None = None
    input_mode: InputMode = "stdin"
    allowed_tools: tuple[str, ...] | None = None
    disallowed_tools: tuple[str, ...] | None = None
    tools: tuple[str, ...] | None = None
    add_dirs: tuple[str | Path, ...] | None = None
    permission_mode: PermissionMode | None = None
    system_prompt: str | None = None
    append_system_prompt: str | None = None
    settings: str | None = None
    session_id: str | None = None
    continue_last_session: bool | None = None
    fork_session: bool | None = None
    extra_args: tuple[str, ...] | None = None
    env: Mapping[str, str] | None = None


@dataclass(frozen=True)
class CodexRunOptions:
    cwd: str | Path | None = None
    model: str | None = None
    reasoning_effort: CodexReasoningEffort | None = None
    timeout_seconds: float | None = None
    input_mode: InputMode | None = None
    permission_mode: CodexPermissionMode | None = None
    session_id: str | None = None
    continue_last_session: bool | None = None
    skip_git_repo_check: bool | None = None
    ignore_user_config: bool | None = None
    ignore_rules: bool | None = None
    add_dirs: tuple[str | Path, ...] | None = None
    profile: str | None = None
    config_overrides: tuple[str, ...] | None = None
    extra_args: tuple[str, ...] | None = None
    resume_extra_args: tuple[str, ...] | None = None
    env: Mapping[str, str] | None = None


@dataclass(frozen=True)
class GrokRunOptions:
    """Options for GrokClient.

    Prompt delivery (stdin vs argv) is handled transparently by GrokClient.
    No input_mode is exposed. Use --prompt-file automatically for very long prompts.

    ``tools`` and ``excluded_tools`` control which built-in tools the model can
    see. ``permission_allow_rules`` and ``permission_deny_rules`` instead decide
    whether visible tool calls are approved.
    """

    cwd: str | Path | None = None
    model: str | None = None
    effort: GrokEffort | None = None
    timeout_seconds: float | None = None
    permission_mode: GrokPermissionMode | None = None
    session_id: str | None = None
    continue_last_session: bool | None = None
    fork_session: bool | None = None
    permission_allow_rules: tuple[str, ...] | None = None
    permission_deny_rules: tuple[str, ...] | None = None
    tools: tuple[str, ...] | None = None
    excluded_tools: tuple[str, ...] | None = None
    system_prompt: str | None = None
    add_dirs: tuple[str | Path, ...] | None = None
    max_turns: int | None = None
    extra_args: tuple[str, ...] | None = None
    env: Mapping[str, str] | None = None


@dataclass(frozen=True)
class AntigravityRunOptions:
    """Options for one ``agy`` invocation.

    ``session_id`` resumes an Antigravity conversation (``--conversation``).
    ``input_mode="stdin"`` (the default) sends the prompt as one stream-json
    message on stdin; ``"argv"`` passes it as ``--print=<prompt>``.
    ``sandbox`` and ``disable_slash_commands`` emit ``--flag`` for ``True`` and
    ``--flag=false`` for ``False``; ``None`` leaves the CLI setting alone.
    """

    cwd: str | Path | None = None
    model: str | None = None
    effort: AntigravityEffort | None = None
    timeout_seconds: float | None = None
    input_mode: InputMode | None = None
    permission_mode: AntigravityPermissionMode | None = None
    session_id: str | None = None
    continue_last_session: bool | None = None
    add_dirs: tuple[str | Path, ...] | None = None
    agent: str | None = None
    project: str | None = None
    settings: str | None = None
    sandbox: bool | None = None
    disable_slash_commands: bool | None = None
    print_timeout_seconds: float | None = None
    log_file: str | Path | None = None
    extra_args: tuple[str, ...] | None = None
    env: Mapping[str, str] | None = None


@dataclass(frozen=True)
class RateLimitRetryPolicy:
    """Controls opt-in retry behavior for parseable rate-limit responses.

    Local AI CLIs often expose reset metadata in error text, so the policy is
    budget-based: callers decide how long an operation may wait.
    """

    max_wait_seconds: float | None
    label: str | None = None

    def __post_init__(self) -> None:
        if self.max_wait_seconds is not None and self.max_wait_seconds < 0:
            raise ValueError("max_wait_seconds must be None or >= 0")


@dataclass(frozen=True)
class CommandMetadata:
    argv: tuple[str, ...]
    cwd: str | None
    elapsed_ms: float


@dataclass(frozen=True)
class ProviderFailure:
    """A capacity or server failure extracted from provider diagnostics."""

    kind: Literal["capacity", "server_error"]
    signal: str
    message: str
    retry_after_seconds: float | None = None


@dataclass(frozen=True)
class FailedAttempt:
    when: datetime
    failure: ProviderFailure


@dataclass(frozen=True)
class ClaudeJsonPayload:
    type: str | None
    subtype: str | None
    is_error: bool | None
    duration_ms: int | None
    duration_api_ms: int | None
    num_turns: int | None
    result: str | None
    stop_reason: str | None
    session_id: str | None
    total_cost_usd: float | None
    structured_output: Any | None
    usage: dict[str, Any]
    model_usage: dict[str, dict[str, Any]]
    permission_denials: list[Any]
    uuid: str | None
    extras: dict[str, Any]
    _structured_output_present: bool = field(default=False, repr=False)

    @property
    def has_structured_output(self) -> bool:
        return self._structured_output_present

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClaudeJsonPayload":
        used = {
            "type",
            "subtype",
            "is_error",
            "duration_ms",
            "duration_api_ms",
            "num_turns",
            "result",
            "stop_reason",
            "session_id",
            "total_cost_usd",
            "structured_output",
            "usage",
            "modelUsage",
            "permission_denials",
            "uuid",
        }
        raw_usage = data.get("usage")
        raw_model_usage = data.get("modelUsage")
        raw_permission_denials = data.get("permission_denials")
        return cls(
            type=data.get("type"),
            subtype=data.get("subtype"),
            is_error=data.get("is_error"),
            duration_ms=data.get("duration_ms"),
            duration_api_ms=data.get("duration_api_ms"),
            num_turns=data.get("num_turns"),
            result=data.get("result"),
            stop_reason=data.get("stop_reason"),
            session_id=data.get("session_id"),
            total_cost_usd=data.get("total_cost_usd"),
            structured_output=data.get("structured_output"),
            usage=raw_usage if isinstance(raw_usage, dict) else {},
            model_usage=raw_model_usage if isinstance(raw_model_usage, dict) else {},
            permission_denials=(
                raw_permission_denials if isinstance(raw_permission_denials, list) else []
            ),
            uuid=data.get("uuid"),
            extras={key: value for key, value in data.items() if key not in used},
            _structured_output_present="structured_output" in data,
        )


@dataclass(frozen=True)
class CodexJsonPayload:
    thread_id: str | None
    result: str | None
    usage: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    error: dict[str, Any] | None
    structured_output: Any | None
    _structured_output_present: bool = field(default=False, repr=False)
    usage_diagnostics: tuple[str, ...] = ()
    usage_scope: Literal["invocation", "cumulative", "unknown"] = "unknown"

    @property
    def has_structured_output(self) -> bool:
        return self._structured_output_present


@dataclass(frozen=True)
class GrokJsonPayload:
    """Payload returned by grok -p --output-format json.

    Much thinner than Claude's envelope. No usage/cost/num_turns.
    duration_ms is populated client-side by the wrapper.
    """

    text: str | None
    stop_reason: str | None
    session_id: str | None
    request_id: str | None
    thought: str | None
    structured_output: Any | None
    duration_ms: int | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    _structured_output_present: bool = field(default=False, repr=False)

    @property
    def has_structured_output(self) -> bool:
        return self._structured_output_present

    @property
    def cancellation_category(self) -> str | None:
        value = _first_present(
            self.extras,
            "cancellationCategory",
            "cancellation_category",
        )
        return value if isinstance(value, str) else None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GrokJsonPayload":
        # Grok uses camelCase in JSON: stopReason, sessionId, structuredOutput
        used = {
            "text",
            "stopReason",
            "stop_reason",
            "sessionId",
            "session_id",
            "requestId",
            "request_id",
            "thought",
            "structuredOutput",
            "structured_output",
            "duration_ms",
        }
        text = data.get("text")
        stop_reason = _first_present(data, "stopReason", "stop_reason")
        session_id = _first_present(data, "sessionId", "session_id")
        request_id = _first_present(data, "requestId", "request_id")
        thought = data.get("thought")
        structured_output = _first_present(data, "structuredOutput", "structured_output")
        return cls(
            text=text if isinstance(text, str) else None,
            stop_reason=stop_reason if isinstance(stop_reason, str) else None,
            session_id=session_id if isinstance(session_id, str) else None,
            request_id=request_id if isinstance(request_id, str) else None,
            thought=thought if isinstance(thought, str) else None,
            structured_output=structured_output,
            duration_ms=data.get("duration_ms"),
            extras={key: value for key, value in data.items() if key not in used},
            _structured_output_present=bool(
                "structuredOutput" in data or "structured_output" in data
            ),
        )


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(frozen=True)
class AntigravityAgentError:
    """The structured ``AGY_ERROR: {...}`` record ``agy`` prints on stderr.

    ``status`` is a canonical status name such as ``RESOURCE_EXHAUSTED``.
    ``error_code`` is an HTTP status when ``code_kind`` is ``"http"`` and a
    gRPC code number when it is ``"grpc"``. ``retryable`` is agy's own verdict.
    """

    short_error: str | None
    status: str | None
    error_code: int | None
    code_kind: str | None
    retryable: bool | None
    error_id: str | None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AntigravityAgentError":
        retryable = data.get("retryable")
        return cls(
            short_error=_str_or_none(data.get("short_error")),
            status=_str_or_none(data.get("status")),
            error_code=_int_or_none(data.get("error_code")),
            code_kind=_str_or_none(data.get("code_kind")),
            retryable=retryable if isinstance(retryable, bool) else None,
            error_id=_str_or_none(data.get("error_id")),
            raw=dict(data),
        )


@dataclass(frozen=True)
class AntigravityJsonPayload:
    """The final ``result`` of one ``agy`` stream-json run plus its events.

    ``usage``, ``num_turns``, and ``duration_seconds`` are agy's
    conversation-wide totals, so they are cumulative when the run resumed a
    conversation; ``usage_scope`` records which. ``step_usage`` sums the usage
    of the steps this invocation completed and is ``None`` when the stream was
    incomplete. ``invocation_usage`` picks the per-invocation counters.
    ``duration_ms`` is measured client-side and ``requested_model`` is the
    ``--model`` value the client sent, if any.
    """

    conversation_id: str | None
    status: str | None
    response: str | None
    error: str | None
    finished_reason: str | None
    duration_seconds: float | None
    num_turns: int | None
    usage: dict[str, Any]
    denied_actions: tuple[dict[str, Any], ...]
    structured_output: Any | None
    extras: dict[str, Any] = field(default_factory=dict)
    events: tuple[dict[str, Any], ...] = ()
    step_usage: dict[str, int] | None = None
    usage_scope: UsageScope = "unknown"
    requested_model: str | None = None
    duration_ms: int | None = None
    stream_diagnostics: tuple[str, ...] = ()
    _structured_output_present: bool = field(default=False, repr=False)

    @property
    def session_id(self) -> str | None:
        """Cross-provider alias for ``conversation_id``."""
        return self.conversation_id

    @property
    def has_structured_output(self) -> bool:
        return self._structured_output_present

    @property
    def permission_mode(self) -> str | None:
        """The tool-approval posture agy reported in its ``init`` event."""
        for event in self.events:
            init = event.get("init") if event.get("event") == "init" else None
            if isinstance(init, dict):
                return _str_or_none(init.get("permission_mode"))
        return None

    @property
    def invocation_usage(self) -> dict[str, Any] | None:
        """Usage counters for this invocation only, when they are known."""
        if self.usage_scope == "invocation":
            return self.usage
        return self.step_usage

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        events: tuple[dict[str, Any], ...] = (),
        step_usage: dict[str, int] | None = None,
        stream_diagnostics: tuple[str, ...] = (),
    ) -> "AntigravityJsonPayload":
        used = {
            "conversation_id",
            "status",
            "response",
            "error",
            "finished_reason",
            "duration_seconds",
            "num_turns",
            "usage",
            "denied_actions",
            "structured_output",
        }
        duration = data.get("duration_seconds")
        raw_usage = data.get("usage")
        raw_denied = data.get("denied_actions")
        return cls(
            conversation_id=_str_or_none(data.get("conversation_id")) or None,
            status=_str_or_none(data.get("status")),
            response=_str_or_none(data.get("response")),
            error=_str_or_none(data.get("error")),
            finished_reason=_str_or_none(data.get("finished_reason")),
            duration_seconds=(
                float(duration)
                if isinstance(duration, (int, float)) and not isinstance(duration, bool)
                else None
            ),
            num_turns=_int_or_none(data.get("num_turns")),
            usage=dict(raw_usage) if isinstance(raw_usage, dict) else {},
            denied_actions=(
                tuple(dict(item) for item in raw_denied if isinstance(item, dict))
                if isinstance(raw_denied, list)
                else ()
            ),
            structured_output=data.get("structured_output"),
            extras={key: value for key, value in data.items() if key not in used},
            events=events,
            step_usage=step_usage,
            stream_diagnostics=stream_diagnostics,
            _structured_output_present="structured_output" in data,
        )


@dataclass(frozen=True)
class TextRunResult:
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    text: str


@dataclass(frozen=True)
class JsonRunResult:
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    payload: ClaudeJsonPayload


@dataclass(frozen=True)
class StructuredRunResult(Generic[TStructured]):
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    payload: ClaudeJsonPayload
    structured_output: TStructured


@dataclass(frozen=True)
class CodexJsonRunResult:
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    payload: CodexJsonPayload


@dataclass(frozen=True)
class CodexStructuredRunResult(Generic[TStructured]):
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    payload: CodexJsonPayload
    structured_output: TStructured


@dataclass(frozen=True)
class GrokJsonRunResult:
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    payload: GrokJsonPayload


@dataclass(frozen=True)
class GrokStructuredRunResult(Generic[TStructured]):
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    payload: GrokJsonPayload
    structured_output: TStructured


@dataclass(frozen=True)
class AntigravityJsonRunResult:
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    payload: AntigravityJsonPayload


@dataclass(frozen=True)
class AntigravityStructuredRunResult(Generic[TStructured]):
    command: CommandMetadata
    stdout: str
    stderr: str
    returncode: int
    payload: AntigravityJsonPayload
    structured_output: TStructured
