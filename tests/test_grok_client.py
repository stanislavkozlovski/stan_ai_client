from __future__ import annotations

import json
import os
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest

from stan_ai_client import (
    ApprovalRequiredError,
    GrokApprovalRequiredError,
    GrokCancelledError,
    GrokClient,
    GrokCodeError,
    GrokEffort,
    GrokMalformedStructuredOutputError,
    GrokNetworkUnavailableError,
    GrokRunOptions,
    NetworkUnavailableError,
)
from stan_ai_client.exceptions import (
    GrokExecutableNotFoundError,
    GrokProcessError,
    GrokUnclassifiedProviderError,
    GrokProtocolError,
    GrokRateLimitError,
    GrokStructuredOutputMissingError,
    GrokStructuredOutputValidationError,
)
from stan_ai_client.schema import StructuredSchema
from stan_ai_client.types import GrokJsonPayload


def test_grok_client_init_defaults() -> None:
    client = GrokClient()
    assert client.executable == "grok"
    assert client.default_model == "grok-4.7"
    assert client.default_timeout_seconds == 120.0


def test_grok_options_no_input_mode() -> None:
    opts = GrokRunOptions(session_id="sid123")
    assert opts.session_id == "sid123"
    assert not hasattr(opts, "input_mode")


@patch("stan_ai_client.grok.execute_command")
def test_run_text_success(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = "hello world\n"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    result = client.run_text("say hi")
    assert result.text == "hello world"
    argv = mock_exec.call_args[0][0].argv
    assert "grok" in " ".join(argv)
    assert "--no-auto-update" in argv
    assert "--model" in argv
    assert argv[argv.index("--model") + 1] == "grok-4.7"
    assert "--effort" not in argv


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
@patch("stan_ai_client.grok.execute_command")
def test_run_text_passes_supported_effort(mock_exec: Mock, effort: GrokEffort) -> None:
    mock_exec.return_value.stdout = "ok\n"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    GrokClient().run_text("hello", options=GrokRunOptions(model="grok-4.7", effort=effort))

    argv = mock_exec.call_args[0][0].argv
    assert argv[argv.index("--model") + 1] == "grok-4.7"
    assert argv[argv.index("--effort") + 1] == effort


@pytest.mark.parametrize(
    "client, options, model",
    [
        (GrokClient(default_model="grok-4.6"), None, "grok-4.6"),
        (GrokClient(default_options=GrokRunOptions(model="grok-4.5")), None, "grok-4.5"),
        (GrokClient(), GrokRunOptions(model="grok-4.7-build-fast"), "grok-4.7-build-fast"),
        (GrokClient(), GrokRunOptions(model="grok-build"), "grok-build"),
        (GrokClient(), GrokRunOptions(model="custom-model"), "custom-model"),
    ],
)
@patch("stan_ai_client.grok.execute_command")
def test_invalid_effective_model_fails_before_launch(
    mock_exec: Mock, client: GrokClient, options: GrokRunOptions | None, model: str
) -> None:
    with pytest.raises(ValueError) as exc_info:
        client.run_json("hello", options=options)
    assert model in str(exc_info.value)
    assert "Choose grok-4.7" in str(exc_info.value)
    mock_exec.assert_not_called()


@pytest.mark.parametrize("effort", ["ultra", "max"])
@patch("stan_ai_client.grok.execute_command")
def test_invalid_effective_effort_fails_before_launch(mock_exec: Mock, effort: str) -> None:
    client = GrokClient(default_options=GrokRunOptions(effort=cast(Any, effort)))
    with pytest.raises(ValueError, match=f"does not support effort '{effort}'") as exc_info:
        client.run_json("hello")
    assert "Choose low, medium, high, xhigh" in str(exc_info.value)
    mock_exec.assert_not_called()


@pytest.mark.parametrize(
    "extra_args",
    [
        ("--model", "grok-4.7"),
        ("--model=grok-4.7",),
        ("-m", "grok-4.6"),
        ("-mgrok-4.7",),
        ("-m=grok-4.7",),
        ("-cmgrok-4.7",),
    ],
)
@patch("stan_ai_client.grok.execute_command")
def test_raw_model_flags_fail_before_launch(mock_exec: Mock, extra_args: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="already passes --model grok-4.7"):
        GrokClient().run_text("hello", options=GrokRunOptions(extra_args=extra_args))
    mock_exec.assert_not_called()


@pytest.mark.parametrize(
    "extra_args", [("--effort=ultra",), ("--reasoning-effort", "max"), ("--effort",)]
)
@patch("stan_ai_client.grok.execute_command")
def test_invalid_raw_efforts_fail_before_launch(mock_exec: Mock, extra_args: tuple[str, ...]) -> None:
    client = GrokClient(default_options=GrokRunOptions(extra_args=extra_args))
    with pytest.raises(ValueError, match="Choose low, medium, high, xhigh"):
        client.run_text("hello")
    mock_exec.assert_not_called()


@pytest.mark.parametrize("raw_effort", [("--reasoning-effort=medium",), ("--effort", "xhigh")])
@patch("stan_ai_client.grok.execute_command")
def test_extra_args_preserve_supported_flags(mock_exec: Mock, raw_effort: tuple[str, ...]) -> None:
    mock_exec.return_value.stdout = "ok"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0
    extra_args = ("--no-memory", *raw_effort, "--", "--model=literal-prompt")

    GrokClient().run_text("hello", options=GrokRunOptions(extra_args=extra_args))

    argv = mock_exec.call_args[0][0].argv
    assert argv[-len(extra_args):] == extra_args


@patch("stan_ai_client.grok.execute_command")
def test_grok_auto_mode_uses_native_permission_mode_without_bypass(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = "done\n"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    GrokClient().run_text(
        "hello",
        options=GrokRunOptions(permission_mode="auto"),
    )

    argv = mock_exec.call_args[0][0].argv
    assert argv[argv.index("--permission-mode") + 1] == "auto"
    assert "--always-approve" not in argv
    assert "bypassPermissions" not in argv


@patch("stan_ai_client.grok.execute_command")
def test_grok_auto_mode_surfaces_verbatim_approval_prompt(mock_exec: Mock) -> None:
    approval_prompt = "  Approve running the command?\nReply in GitHub.  "
    stdout = json.dumps(
        {
            "text": approval_prompt,
            "stopReason": "Cancelled",
            "cancellationCategory": "permission_cancelled",
            "sessionId": "session-1",
        }
    )
    mock_exec.return_value.stdout = stdout
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    with pytest.raises(GrokApprovalRequiredError) as excinfo:
        GrokClient().run_json(
            "run command",
            options=GrokRunOptions(permission_mode="auto"),
        )

    error = excinfo.value
    assert isinstance(error, ApprovalRequiredError)
    assert isinstance(error, GrokProcessError)
    assert error.approval_prompt == approval_prompt
    assert error.returncode == 0
    assert error.stdout == stdout
    assert error.session_id == "session-1"
    assert error.cancellation_category == "permission_cancelled"


@patch("stan_ai_client.grok.execute_command")
def test_grok_auto_mode_surfaces_unambiguous_structured_permission_cancellation(
    mock_exec: Mock,
) -> None:
    approval_prompt = "Approve running the command?"
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": approval_prompt,
            "stopReason": "Cancelled",
            "cancellationCategory": "permission_cancelled",
            "sessionId": "session-1",
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, bool]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
    )

    with pytest.raises(GrokApprovalRequiredError) as excinfo:
        GrokClient().run_structured(
            "run command",
            schema=schema,
            options=GrokRunOptions(permission_mode="auto"),
        )

    assert excinfo.value.approval_prompt == approval_prompt


@patch("stan_ai_client.grok.execute_command")
def test_grok_auto_mode_keeps_unrelated_cancellation_distinct(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": "cancelled by caller",
            "stopReason": "Cancelled",
            "cancellationCategory": "user_cancelled",
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    with pytest.raises(GrokCancelledError) as excinfo:
        GrokClient().run_json(
            "hello",
            options=GrokRunOptions(permission_mode="auto"),
        )

    assert not isinstance(excinfo.value, ApprovalRequiredError)


@patch("stan_ai_client.grok.execute_command")
def test_grok_auto_mode_does_not_misclassify_unrelated_nonzero_exit(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {"type": "error", "message": "Approval required for a tool"}
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 1

    with pytest.raises(GrokProcessError) as excinfo:
        GrokClient().run_json(
            "hello",
            options=GrokRunOptions(permission_mode="auto"),
        )

    assert not isinstance(excinfo.value, ApprovalRequiredError)


@patch("stan_ai_client.grok.execute_command")
def test_grok_auto_mode_does_not_classify_json_shaped_text_output(
    mock_exec: Mock,
) -> None:
    stdout = json.dumps(
        {
            "text": "Approve this action",
            "cancellationCategory": "permission_cancelled",
        }
    )
    mock_exec.return_value.stdout = stdout
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    result = GrokClient().run_text(
        "return JSON",
        options=GrokRunOptions(permission_mode="auto"),
    )

    assert result.text == stdout


@patch("stan_ai_client.grok.execute_command")
def test_session_id_uses_named_session_flag(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = "ok\n"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    client.run_text("say hi", options=GrokRunOptions(session_id="sid123"))

    argv = mock_exec.call_args[0][0].argv
    assert "--session-id" in argv
    assert argv[argv.index("--session-id") + 1] == "sid123"
    assert "--resume" not in argv


@patch("stan_ai_client.grok.execute_command")
def test_policy_rules_are_repeated_flags(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = "ok\n"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    options = GrokRunOptions(
        permission_allow_rules=("Bash(git *)", "Read"),
        permission_deny_rules=("Write", "Edit"),
    )

    client = GrokClient()
    client.run_text("say hi", options=options)

    argv = mock_exec.call_args[0][0].argv
    assert argv.count("--allow") == 2
    assert argv[argv.index("--allow") + 1] == "Bash(git *)"
    assert argv[argv.index("--allow", argv.index("--allow") + 1) + 1] == "Read"
    assert argv.count("--deny") == 2
    assert argv[argv.index("--deny") + 1] == "Write"
    assert argv[argv.index("--deny", argv.index("--deny") + 1) + 1] == "Edit"


@patch("stan_ai_client.grok.execute_command")
def test_permission_rules_and_tool_inventory_use_distinct_flags(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = "ok\n"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    client.run_text(
        "say hi",
        options=GrokRunOptions(
            permission_allow_rules=("read_file",),
            permission_deny_rules=("run_terminal_cmd",),
            tools=("read_file", "grep", "list_dir"),
            excluded_tools=("web_fetch", "web_search"),
        ),
    )

    argv = mock_exec.call_args[0][0].argv
    assert argv.count("--tools") == 1
    assert argv.count("--disallowed-tools") == 1
    assert argv[argv.index("--allow") + 1] == "read_file"
    assert argv[argv.index("--deny") + 1] == "run_terminal_cmd"
    assert argv[argv.index("--tools") + 1] == "read_file,grep,list_dir"
    assert argv[argv.index("--disallowed-tools") + 1] == "web_fetch,web_search"


@patch("stan_ai_client.grok.execute_command")
def test_tool_and_permission_options_preserve_default_and_empty_override_semantics(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = "ok\n"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0
    client = GrokClient(
        default_options=GrokRunOptions(
            permission_allow_rules=("read_file",),
            permission_deny_rules=("run_terminal_cmd",),
            tools=("read_file",),
            excluded_tools=("web_fetch",),
        )
    )

    client.run_text("use defaults", options=GrokRunOptions())
    default_argv = mock_exec.call_args[0][0].argv
    assert default_argv[default_argv.index("--allow") + 1] == "read_file"
    assert default_argv[default_argv.index("--deny") + 1] == "run_terminal_cmd"
    assert default_argv[default_argv.index("--tools") + 1] == "read_file"
    assert default_argv[default_argv.index("--disallowed-tools") + 1] == "web_fetch"

    client.run_text(
        "clear defaults",
        options=GrokRunOptions(
            permission_allow_rules=(),
            permission_deny_rules=(),
            tools=(),
            excluded_tools=(),
        ),
    )
    cleared_argv = mock_exec.call_args[0][0].argv
    assert "--allow" not in cleared_argv
    assert "--deny" not in cleared_argv
    assert cleared_argv[cleared_argv.index("--tools") + 1] == ""
    assert cleared_argv[cleared_argv.index("--disallowed-tools") + 1] == ""


@patch("stan_ai_client.grok.execute_command")
def test_add_dirs_do_not_emit_cwd_flags(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = "ok\n"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    client.run_text(
        "say hi",
        options=GrokRunOptions(cwd="/tmp/repo", add_dirs=("/tmp/extra",)),
    )

    prepared = mock_exec.call_args[0][0]
    assert prepared.cwd == "/tmp/repo"
    assert "--cwd" not in prepared.argv


@patch("stan_ai_client.grok.execute_command")
def test_run_json_success(mock_exec: Mock) -> None:
    payload = '{"text": "ok", "stopReason": "EndTurn", "sessionId": "s1", "requestId": "r1"}'
    mock_exec.return_value.stdout = payload
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    res = client.run_json("test")
    assert isinstance(res.payload, GrokJsonPayload)
    assert res.payload.text == "ok"
    assert res.payload.session_id == "s1"
    assert isinstance(res.payload.duration_ms, int)


@patch("stan_ai_client.grok.execute_command")
def test_run_json_error_envelope_raises_process_error(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"type": "error", "message": "boom"}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    with pytest.raises(GrokProcessError) as exc:
        client.run_json("test")

    assert "boom" in str(exc.value)
    assert exc.value.returncode == 0
    assert exc.value.payload is not None
    assert exc.value.payload.extras["type"] == "error"


@patch("stan_ai_client.grok.execute_command")
def test_grok_dns_error_uses_common_and_provider_network_types(
    mock_exec: Mock,
    july_31_dns_diagnostic: str,
) -> None:
    stdout = json.dumps(
        {
            "type": "error",
            "message": f"{july_31_dns_diagnostic}\nstream disconnected",
        }
    )
    stderr = "provider stream disconnected"
    mock_exec.return_value.stdout = stdout
    mock_exec.return_value.stderr = stderr
    mock_exec.return_value.returncode = 1

    with pytest.raises(NetworkUnavailableError) as excinfo:
        GrokClient().run_json("hello")

    error = excinfo.value
    assert isinstance(error, GrokNetworkUnavailableError)
    assert isinstance(error, GrokProcessError)
    assert isinstance(error, GrokCodeError)
    assert error.command.argv[0] == "grok"
    assert error.returncode == 1
    assert error.stdout == stdout
    assert error.stderr == stderr
    assert error.payload is not None
    assert error.payload.extras["message"] == (
        f"{july_31_dns_diagnostic}\nstream disconnected"
    )


@patch("stan_ai_client.grok.execute_command")
def test_grok_plain_stdout_error_is_network_unavailable(
    mock_exec: Mock,
    july_31_dns_diagnostic: str,
) -> None:
    stdout = f"Error: {july_31_dns_diagnostic}"
    mock_exec.return_value.stdout = stdout
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 1

    with pytest.raises(GrokNetworkUnavailableError) as excinfo:
        GrokClient().run_text("hello")

    assert excinfo.value.stdout == stdout
    assert excinfo.value.payload is None


@patch("stan_ai_client.grok.execute_command")
def test_grok_nested_error_cause_is_network_unavailable(
    mock_exec: Mock,
    july_31_dns_diagnostic: str,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "type": "error",
            "error": {"cause": {"message": july_31_dns_diagnostic}},
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 1

    with pytest.raises(GrokNetworkUnavailableError):
        GrokClient().run_text("hello")


@patch("stan_ai_client.grok.execute_command")
def test_grok_stderr_rate_limit_precedes_network_payload(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {"type": "error", "message": "Network is unreachable"}
    )
    mock_exec.return_value.stderr = "429 rate limit exceeded, retry after 5"
    mock_exec.return_value.returncode = 1

    with pytest.raises(GrokRateLimitError) as excinfo:
        GrokClient().run_text("hello")

    assert excinfo.value.retry_after_seconds == 65
    assert not isinstance(excinfo.value, NetworkUnavailableError)


@patch("stan_ai_client.grok.execute_command")
def test_grok_ignores_network_prose_in_stdout_and_disconnect_alone(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": "diff --git a/doc.md b/doc.md\n+network is unreachable",
            "stopReason": "EndTurn",
        }
    )
    mock_exec.return_value.stderr = "stream disconnected"
    mock_exec.return_value.returncode = 1

    with pytest.raises(GrokProcessError) as excinfo:
        GrokClient().run_text("quote the diff")

    assert type(excinfo.value) is GrokUnclassifiedProviderError
    assert not isinstance(excinfo.value, NetworkUnavailableError)


@patch("stan_ai_client.grok.execute_command")
def test_grok_successful_network_prose_is_ordinary_output(mock_exec: Mock) -> None:
    stdout = "The documentation says network is unreachable.\n"
    mock_exec.return_value.stdout = stdout
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    result = GrokClient().run_text("quote the documentation")

    assert result.text == stdout.strip()


@patch("stan_ai_client.grok.execute_command")
def test_run_text_error_envelope_raises_process_error(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"type": "error", "message": "boom"}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    with pytest.raises(GrokProcessError) as exc:
        client.run_text("test")

    assert "boom" in str(exc.value)
    assert exc.value.returncode == 0
    assert exc.value.payload is not None
    assert exc.value.payload.extras["type"] == "error"


@patch("stan_ai_client.grok.execute_command")
def test_run_structured(mock_exec: Mock) -> None:
    payload = '{"text": "{\\"ans\\":42}", "stopReason": "EndTurn", "structuredOutput": {"ans": 42}}'
    mock_exec.return_value.stdout = payload
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {"ans": {"type": "integer"}},
            "required": ["ans"],
            "additionalProperties": False,
        }
    )
    client = GrokClient()
    res = client.run_structured("return ans", schema=schema)
    assert res.structured_output == {"ans": 42}


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_recovers_one_json_value_from_text_when_output_is_null(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": '{"ans": 42}',
            "stopReason": "EndTurn",
            "sessionId": "s1",
            "structuredOutput": None,
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {"ans": {"type": "integer"}},
            "required": ["ans"],
            "additionalProperties": False,
        }
    )
    result = GrokClient().run_structured("return ans", schema=schema)

    assert result.structured_output == {"ans": 42}
    assert result.payload.session_id == "s1"


@pytest.mark.parametrize("text", ["", "not JSON", '"fallback"', '{"broken":'])
@patch("stan_ai_client.grok.execute_command")
def test_run_structured_accepts_null_output_when_schema_allows_it(
    mock_exec: Mock,
    text: str,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": text,
            "stopReason": "EndTurn",
            "sessionId": "s1",
            "structuredOutput": None,
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[None] = StructuredSchema.from_dict({"type": "null"})
    result = GrokClient().run_structured("return null", schema=schema)

    assert result.structured_output is None
    assert result.payload.session_id == "s1"
    assert result.payload.structured_output is None


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_classifies_concatenated_text_before_schema_validation(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": '{"ans": 1}{"ans": 2}{"ans": 3}{"ans": 4}',
            "stopReason": "EndTurn",
            "sessionId": "s1",
            "requestId": "r1",
            "structuredOutput": None,
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {"type": "object", "properties": {"ans": {"type": "integer"}}}
    )
    with pytest.raises(GrokMalformedStructuredOutputError) as exc:
        GrokClient().run_structured("return ans", schema=schema)

    assert exc.value.json_value_count == 4
    assert "4 concatenated top-level JSON values" in exc.value.detail
    assert exc.value.session_id == "s1"
    assert exc.value.request_id == "r1"
    assert exc.value.stop_reason == "EndTurn"
    assert exc.value.payload.duration_ms is not None


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_classifies_concatenated_direct_stdout(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"ans": 1}{"ans": 2}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {"type": "object", "properties": {"ans": {"type": "integer"}}}
    )
    with pytest.raises(GrokMalformedStructuredOutputError) as exc:
        GrokClient().run_structured("return ans", schema=schema)

    assert exc.value.json_value_count == 2
    assert "2 concatenated top-level JSON values" in exc.value.detail


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_classifies_truncated_direct_stdout(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"ans":'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {"type": "object", "properties": {"ans": {"type": "integer"}}}
    )
    with pytest.raises(GrokMalformedStructuredOutputError) as exc:
        GrokClient().run_structured("return ans", schema=schema)

    assert exc.value.json_value_count == 0
    assert "before completing a top-level value" in exc.value.detail


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_treats_non_ascii_digit_output_as_non_json(mock_exec: Mock) -> None:
    # "²".isdigit() is True, but a JSON number can only start with an ASCII digit
    # or "-", so this output never was JSON rather than being malformed JSON.
    mock_exec.return_value.stdout = "²3 tokens remaining"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {"type": "object", "properties": {"ans": {"type": "integer"}}}
    )
    with pytest.raises(GrokProtocolError) as exc:
        GrokClient().run_structured("return ans", schema=schema)

    assert not isinstance(exc.value, GrokMalformedStructuredOutputError)
    assert "non-JSON output" in str(exc.value)


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_classifies_truncated_envelope_text(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": '{"ans":',
            "stopReason": "EndTurn",
            "sessionId": "s1",
            "structuredOutput": None,
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {"type": "object", "properties": {"ans": {"type": "integer"}}}
    )
    with pytest.raises(GrokMalformedStructuredOutputError) as exc:
        GrokClient().run_structured("return ans", schema=schema)

    assert exc.value.json_value_count == 0
    assert exc.value.session_id == "s1"
    assert "before completing a top-level value" in exc.value.detail


@pytest.mark.parametrize("text", ['{"ans": 1}{"ans": 2}', '{"ans":'])
@patch("stan_ai_client.grok.execute_command")
def test_raw_schema_preserves_json_like_text_when_output_is_null(
    mock_exec: Mock,
    text: str,
) -> None:
    raw_value = {
        "text": text,
        "stopReason": "EndTurn",
        "structuredOutput": None,
    }
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "stopReason": {"const": "EndTurn"},
                "structuredOutput": {"type": "null"},
            },
            "required": ["text", "stopReason", "structuredOutput"],
            "additionalProperties": False,
        }
    )
    result = GrokClient().run_structured("return domain state", schema=schema)

    assert result.structured_output == raw_value
    assert result.payload.structured_output == raw_value


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_classifies_end_turn_with_null_output_as_missing(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": "",
            "stopReason": "EndTurn",
            "sessionId": "s1",
            "structuredOutput": None,
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    with pytest.raises(GrokStructuredOutputMissingError) as exc:
        GrokClient().run_structured("return object", schema=schema)

    assert exc.value.session_id == "s1"
    assert exc.value.stop_reason == "EndTurn"
    assert exc.value.payload.structured_output is None


@patch("stan_ai_client.grok.execute_command")
def test_null_output_envelope_does_not_fall_back_for_permissive_schema(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": '"hello"',
            "stopReason": "EndTurn",
            "sessionId": "s1",
            "structuredOutput": None,
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    with pytest.raises(GrokStructuredOutputValidationError) as exc:
        GrokClient().run_structured("return object", schema=schema)

    assert exc.value.structured_output == "hello"
    assert exc.value.payload.session_id == "s1"
    assert exc.value.payload.structured_output is None


@patch("stan_ai_client.grok.execute_command")
def test_null_output_envelope_falls_back_for_explicit_raw_schema(
    mock_exec: Mock,
) -> None:
    raw_value = {
        "text": '"hello"',
        "stopReason": "EndTurn",
        "sessionId": "domain-session",
        "structuredOutput": None,
    }
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "stopReason": {"const": "EndTurn"},
                "sessionId": {"type": "string"},
                "structuredOutput": {"type": "null"},
            },
            "required": ["text", "stopReason", "sessionId", "structuredOutput"],
            "additionalProperties": False,
        }
    )
    result = GrokClient().run_structured("return domain state", schema=schema)

    assert result.structured_output == raw_value
    assert result.payload.structured_output == raw_value


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_classifies_permission_cancellation_before_validation(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": "",
            "stopReason": "Cancelled",
            "sessionId": "s1",
            "requestId": "r1",
            "cancellationCategory": "permission_cancelled",
            "structuredOutput": None,
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    with pytest.raises(GrokCancelledError) as exc:
        GrokClient().run_structured("return object", schema=schema)

    assert exc.value.session_id == "s1"
    assert exc.value.request_id == "r1"
    assert exc.value.stop_reason == "Cancelled"
    assert exc.value.cancellation_category == "permission_cancelled"
    assert exc.value.payload.duration_ms is not None
    assert "permission_cancelled" in str(exc.value)
    assert exc.value.returncode == 0
    assert isinstance(exc.value, GrokProcessError)
    assert not isinstance(exc.value, GrokProtocolError)


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_cancellation_wins_over_partial_structured_output(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": '{"ans": 42}',
            "stopReason": "Cancelled",
            "sessionId": "s1",
            "structuredOutput": {"ans": 42},
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {"type": "object", "properties": {"ans": {"type": "integer"}}}
    )
    with pytest.raises(GrokCancelledError):
        GrokClient().run_structured("return ans", schema=schema)


@pytest.mark.parametrize(
    "payload",
    [
        {"stopReason": "Cancelled"},
        {"stopReason": "Cancelled", "structuredOutput": {"ans": 42}},
    ],
)
@patch("stan_ai_client.grok.execute_command")
def test_run_structured_classifies_stop_reason_only_cancellation(
    mock_exec: Mock,
    payload: dict[str, object],
) -> None:
    mock_exec.return_value.stdout = json.dumps(payload)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    with pytest.raises(GrokCancelledError) as exc:
        GrokClient().run_structured("return object", schema=schema)

    assert exc.value.stop_reason == "Cancelled"
    assert exc.value.session_id is None
    assert exc.value.request_id is None


@patch("stan_ai_client.grok.execute_command")
def test_unrelated_schema_key_does_not_recover_cancellation(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": "",
            "stopReason": "Cancelled",
            "sessionId": "s1",
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {"text": {"type": "string"}},
        }
    )
    with pytest.raises(GrokCancelledError):
        GrokClient().run_structured("return object", schema=schema)


@patch("stan_ai_client.grok.execute_command")
def test_cancellation_recovery_requires_every_raw_key_be_modeled(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "stopReason": "Cancelled",
            "cancellationCategory": "permission_cancelled",
            "structuredOutput": None,
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {"stopReason": {"type": "string"}},
        }
    )
    with pytest.raises(GrokCancelledError):
        GrokClient().run_structured("return object", schema=schema)


@pytest.mark.parametrize(
    "raw_value",
    [
        {"stopReason": "Cancelled"},
        {"stopReason": "Cancelled", "structuredOutput": None},
        {"text": "domain state", "stopReason": "Cancelled", "structuredOutput": None},
    ],
)
@patch("stan_ai_client.grok.execute_command")
def test_raw_schema_with_cancelled_stop_reason_is_not_control_metadata(
    mock_exec: Mock,
    raw_value: dict[str, object],
) -> None:
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "stopReason": {"const": "Cancelled"},
                "structuredOutput": {"type": "null"},
            },
            "required": ["stopReason"],
            "additionalProperties": False,
        }
    )
    result = GrokClient().run_structured("return domain state", schema=schema)

    assert result.structured_output == raw_value
    assert result.payload.structured_output == raw_value


@patch("stan_ai_client.grok.execute_command")
def test_pattern_properties_raw_cancellation_schema_is_preserved(
    mock_exec: Mock,
) -> None:
    raw_value = {"stopReason": "Cancelled"}
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "patternProperties": {
                "^stopReason$": {"const": "Cancelled"},
            },
            "additionalProperties": False,
        }
    )
    result = GrokClient().run_structured("return domain state", schema=schema)

    assert result.structured_output == raw_value
    assert result.payload.structured_output == raw_value


@patch("stan_ai_client.grok.execute_command")
def test_nonmatching_pattern_properties_do_not_authorize_raw_recovery(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps({"stopReason": "Cancelled"})
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "patternProperties": {"^domain_": {"type": "string"}},
        }
    )
    with pytest.raises(GrokCancelledError):
        GrokClient().run_structured("return domain state", schema=schema)


@patch("stan_ai_client.grok.execute_command")
def test_raw_cancellation_category_schema_is_preserved(mock_exec: Mock) -> None:
    raw_value = {"cancellationCategory": "domain-state"}
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "cancellationCategory": {"const": "domain-state"},
            },
            "required": ["cancellationCategory"],
            "additionalProperties": False,
        }
    )
    result = GrokClient().run_structured("return domain state", schema=schema)

    assert result.structured_output == raw_value
    assert result.payload.structured_output == raw_value


@pytest.mark.parametrize("identifier", ["sessionId", "requestId"])
@patch("stan_ai_client.grok.execute_command")
def test_raw_schema_with_cancelled_stop_reason_and_identifier_is_preserved(
    mock_exec: Mock,
    identifier: str,
) -> None:
    raw_value = {"stopReason": "Cancelled", identifier: "domain-id"}
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "stopReason": {"const": "Cancelled"},
                identifier: {"type": "string"},
            },
            "required": ["stopReason", identifier],
            "additionalProperties": False,
        }
    )
    result = GrokClient().run_structured("return domain state", schema=schema)

    assert result.structured_output == raw_value


@pytest.mark.parametrize("composition", ["ref", "allOf", "anyOf", "oneOf"])
@patch("stan_ai_client.grok.execute_command")
def test_composed_raw_cancellation_schema_is_preserved(
    mock_exec: Mock,
    composition: str,
) -> None:
    raw_value = {"stopReason": "Cancelled", "sessionId": "domain-id"}
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    domain_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "stopReason": {"const": "Cancelled"},
            "sessionId": {"type": "string"},
        },
        "required": ["stopReason", "sessionId"],
        "additionalProperties": False,
    }
    schema_dict: dict[str, Any]
    if composition == "ref":
        schema_dict = {
            "$defs": {"DomainState": domain_schema},
            "$ref": "#/$defs/DomainState",
        }
    else:
        schema_dict = {composition: [domain_schema]}

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(schema_dict)
    result = GrokClient().run_structured("return domain state", schema=schema)

    assert result.structured_output == raw_value
    assert result.payload.structured_output == raw_value


@pytest.mark.parametrize("composition", ["anyOf", "oneOf"])
@pytest.mark.parametrize(
    ("payload", "error_type"),
    [
        (
            {"stopReason": "Cancelled", "sessionId": "s1"},
            GrokCancelledError,
        ),
        (
            {
                "text": "",
                "stopReason": "EndTurn",
                "sessionId": "s1",
                "structuredOutput": None,
            },
            GrokStructuredOutputMissingError,
        ),
        (
            {
                "text": '{"ans":',
                "stopReason": "EndTurn",
                "sessionId": "s1",
                "structuredOutput": None,
            },
            GrokMalformedStructuredOutputError,
        ),
    ],
)
@patch("stan_ai_client.grok.execute_command")
def test_raw_recovery_requires_key_in_validating_schema_branch(
    mock_exec: Mock,
    payload: dict[str, object],
    error_type: type[Exception],
    composition: str,
) -> None:
    mock_exec.return_value.stdout = json.dumps(payload)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {
            composition: [
                {
                    "type": "object",
                    "properties": {"sessionId": {"const": "domain-session"}},
                    "required": ["sessionId"],
                },
                {"type": "object"},
            ]
        }
    )
    with pytest.raises(error_type):
        GrokClient().run_structured("return object", schema=schema)


@patch("stan_ai_client.grok.execute_command")
def test_raw_recovery_fails_closed_for_unresolvable_schema_branch(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {"stopReason": "Cancelled", "sessionId": "s1"}
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {
            "anyOf": [
                {"type": "object"},
                {
                    "$ref": "https://example.invalid/domain-schema.json",
                    "properties": {"sessionId": {"type": "string"}},
                },
            ]
        }
    )
    with pytest.raises(GrokCancelledError):
        GrokClient().run_structured("return object", schema=schema)


@patch("stan_ai_client.grok.execute_command")
def test_raw_schema_with_non_string_stop_reason_is_preserved(mock_exec: Mock) -> None:
    raw_value = {"stopReason": 123}
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {"stopReason": {"type": "integer"}},
            "required": ["stopReason"],
            "additionalProperties": False,
        }
    )
    result = GrokClient().run_structured("return numeric state", schema=schema)

    assert result.structured_output == raw_value


@patch("stan_ai_client.grok.execute_command")
def test_run_json_classifies_cancelled_envelope(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": "",
            "stopReason": "Cancelled",
            "sessionId": "s1",
            "cancellationCategory": "permission_cancelled",
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    with pytest.raises(GrokCancelledError) as exc:
        GrokClient().run_json("test")

    assert exc.value.session_id == "s1"
    assert exc.value.cancellation_category == "permission_cancelled"


@patch("stan_ai_client.grok.execute_command")
def test_run_json_classifies_cancelled_envelope_without_optional_metadata(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps({"stopReason": "Cancelled"})
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    with pytest.raises(GrokCancelledError) as exc:
        GrokClient().run_json("test")

    assert exc.value.stop_reason == "Cancelled"
    assert exc.value.session_id is None
    assert exc.value.request_id is None
    assert exc.value.cancellation_category is None


@patch("stan_ai_client.grok.execute_command")
def test_run_json_classifies_cancellation_category_without_stop_reason(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": "",
            "sessionId": "s1",
            "cancellationCategory": "permission_cancelled",
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    with pytest.raises(GrokCancelledError) as exc:
        GrokClient().run_json("test")

    assert exc.value.stop_reason is None
    assert exc.value.session_id == "s1"
    assert exc.value.cancellation_category == "permission_cancelled"


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_classifies_cancellation_category_without_stop_reason(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "text": "",
            "sessionId": "s1",
            "cancellationCategory": "permission_cancelled",
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    with pytest.raises(GrokCancelledError) as exc:
        GrokClient().run_structured("return object", schema=schema)

    assert exc.value.stop_reason is None
    assert exc.value.session_id == "s1"
    assert exc.value.cancellation_category == "permission_cancelled"


@patch("stan_ai_client.grok.execute_command")
def test_malformed_protocol_error_keeps_raw_stdout_out_of_message(mock_exec: Mock) -> None:
    raw_stdout = "sensitive non-json model output"
    mock_exec.return_value.stdout = raw_stdout
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    with pytest.raises(GrokProtocolError) as exc:
        GrokClient().run_structured("return object", schema=schema)

    assert exc.value.stdout == raw_stdout
    assert raw_stdout not in str(exc.value)
    assert "captured on the exception" in str(exc.value)


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_extracts_envelope_before_permissive_raw_schema(
    mock_exec: Mock,
) -> None:
    payload = (
        '{"text": "{\\"ans\\":42}", "stopReason": "EndTurn", '
        '"sessionId": "s1", "structuredOutput": {"ans": 42}}'
    )
    mock_exec.return_value.stdout = payload
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    client = GrokClient()
    res = client.run_structured("return ans", schema=schema)
    assert res.structured_output == {"ans": 42}
    assert res.payload.text == '{"ans":42}'
    assert res.payload.session_id == "s1"


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_falls_back_to_raw_on_envelope_schema_mismatch(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = (
        '{"stopReason": "domain-state", "sessionId": "domain-session", '
        '"structuredOutput": "ok"}'
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "stopReason": {"type": "string"},
                "sessionId": {"type": "string"},
                "structuredOutput": {"type": "string"},
            },
            "required": ["stopReason", "sessionId", "structuredOutput"],
            "additionalProperties": False,
        }
    )
    client = GrokClient()
    res = client.run_structured("return envelope-like fields", schema=schema)
    assert res.structured_output == {
        "stopReason": "domain-state",
        "sessionId": "domain-session",
        "structuredOutput": "ok",
    }
    assert res.payload.structured_output == res.structured_output


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_accepts_falsy_output(mock_exec: Mock) -> None:
    payload = '{"text": "{}", "stopReason": "EndTurn", "structuredOutput": {}}'
    mock_exec.return_value.stdout = payload
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object", "properties": {}, "additionalProperties": False}
    )
    client = GrokClient()
    res = client.run_structured("return empty object", schema=schema)
    assert res.structured_output == {}


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_accepts_raw_schema_object(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"ans": 42}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, int]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {"ans": {"type": "integer"}},
            "required": ["ans"],
            "additionalProperties": False,
        }
    )
    client = GrokClient()
    res = client.run_structured("return ans", schema=schema)
    assert res.structured_output == {"ans": 42}
    assert res.payload.has_structured_output is True
    assert res.payload.structured_output == {"ans": 42}


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_rejects_error_envelope_before_permissive_validation(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = '{"type": "error", "message": "domain error"}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    client = GrokClient()
    with pytest.raises(GrokProcessError) as exc:
        client.run_structured("return domain error", schema=schema)

    assert exc.value.payload is not None
    assert exc.value.payload.extras["type"] == "error"


@patch("stan_ai_client.grok.execute_command")
def test_grok_auto_mode_keeps_error_shaped_structured_output_off_approval_path(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = json.dumps(
        {
            "type": "error",
            "text": "Approve this action",
            "cancellationCategory": "permission_cancelled",
        }
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "type": {"const": "error"},
                "text": {"type": "string"},
                "cancellationCategory": {"const": "permission_cancelled"},
            },
            "required": ["type", "text", "cancellationCategory"],
            "additionalProperties": False,
        }
    )

    with pytest.raises(GrokProcessError) as excinfo:
        GrokClient().run_structured(
            "return an error-shaped object",
            schema=schema,
            options=GrokRunOptions(permission_mode="auto"),
        )

    assert not isinstance(excinfo.value, ApprovalRequiredError)


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_rejects_envelope_without_structured_output(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = (
        '{"text": "plain text", "stopReason": "EndTurn", "sessionId": "s1"}'
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    client = GrokClient()
    with pytest.raises(GrokStructuredOutputMissingError) as exc:
        client.run_structured("return object", schema=schema)

    assert exc.value.payload is not None
    assert exc.value.payload.session_id == "s1"


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_accepts_raw_text_with_metadata_like_keys(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"text": "desc", "sessionId": "s1"}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "sessionId": {"type": "string"},
            },
            "required": ["text", "sessionId"],
            "additionalProperties": False,
        }
    )
    client = GrokClient()
    res = client.run_structured("return text and session id", schema=schema)

    assert res.structured_output == {"text": "desc", "sessionId": "s1"}


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_rejects_structured_output_error_envelope(
    mock_exec: Mock,
) -> None:
    mock_exec.return_value.stdout = (
        '{"structuredOutputError": "schema failed", "text": "plain text"}'
    )
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    client = GrokClient()
    with pytest.raises(GrokStructuredOutputMissingError) as exc:
        client.run_structured("return object", schema=schema)

    assert exc.value.payload is not None
    assert "structuredOutputError" in exc.value.payload.extras


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_accepts_raw_metadata_like_keys(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"sessionId": "abc", "requestId": "req1"}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "sessionId": {"type": "string"},
                "requestId": {"type": "string"},
            },
            "required": ["sessionId", "requestId"],
            "additionalProperties": False,
        }
    )
    client = GrokClient()
    res = client.run_structured("return metadata-like fields", schema=schema)

    assert res.structured_output == {"sessionId": "abc", "requestId": "req1"}


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_preserves_raw_structured_output_key(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"structuredOutput": "ok"}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {"structuredOutput": {"type": "string"}},
            "required": ["structuredOutput"],
            "additionalProperties": False,
        }
    )
    client = GrokClient()
    res = client.run_structured("return structuredOutput", schema=schema)
    assert res.structured_output == {"structuredOutput": "ok"}
    assert res.payload.structured_output == {"structuredOutput": "ok"}


@patch("stan_ai_client.grok.execute_command")
def test_run_structured_preserves_raw_envelope_like_keys(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = '{"text": "desc", "structuredOutput": "ok"}'
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, str]] = StructuredSchema.from_dict(
        {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "structuredOutput": {"type": "string"},
            },
            "required": ["text", "structuredOutput"],
            "additionalProperties": False,
        }
    )
    client = GrokClient()
    res = client.run_structured("return envelope-like fields", schema=schema)
    assert res.structured_output == {"text": "desc", "structuredOutput": "ok"}
    assert res.payload.structured_output == {"text": "desc", "structuredOutput": "ok"}


@pytest.mark.parametrize("text", ['{"ans": 1}', "plain text"])
@patch("stan_ai_client.grok.execute_command")
def test_run_structured_preserves_raw_text_only_value_with_null_output(
    mock_exec: Mock,
    text: str,
) -> None:
    raw_value = {"text": text, "structuredOutput": None}
    mock_exec.return_value.stdout = json.dumps(raw_value)
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    schema: StructuredSchema[dict[str, object]] = StructuredSchema.from_dict(
        {"type": "object"}
    )
    result = GrokClient().run_structured("return raw value", schema=schema)

    assert result.structured_output == raw_value
    assert result.payload.structured_output == raw_value


@patch("stan_ai_client.grok.execute_command")
def test_error_raises_process_error(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = ""
    mock_exec.return_value.stderr = "Error: something bad"
    mock_exec.return_value.returncode = 1

    client = GrokClient()
    with pytest.raises(GrokProcessError) as exc:
        client.run_text("fail")
    assert "something bad" in str(exc.value)


@pytest.mark.parametrize(
    "message",
    [
        "RESOURCE_EXHAUSTED quota exceeded",
        "Resource exhausted quota exceeded",
        "resource-exhausted quota exceeded",
    ],
)
@patch("stan_ai_client.grok.execute_command")
def test_resource_exhausted_raises_rate_limit_error(
    mock_exec: Mock,
    message: str,
) -> None:
    mock_exec.return_value.stdout = ""
    mock_exec.return_value.stderr = message
    mock_exec.return_value.returncode = 1

    client = GrokClient()
    with pytest.raises(GrokRateLimitError) as excinfo:
        client.run_text("fail")

    assert not isinstance(excinfo.value, NetworkUnavailableError)


@patch("stan_ai_client.grok.execute_command")
def test_missing_cwd_is_process_error(mock_exec: Mock) -> None:
    missing_cwd = "/tmp/missing-grok-cwd"
    mock_exec.side_effect = FileNotFoundError(2, "No such file or directory", missing_cwd)

    client = GrokClient()
    with pytest.raises(GrokProcessError) as exc:
        client.run_text("hi", options=GrokRunOptions(cwd=missing_cwd))

    assert exc.value.returncode == 127
    assert exc.value.command.cwd == missing_cwd
    assert "working directory" in str(exc.value)


def test_executable_not_found() -> None:
    client = GrokClient(executable="nonexistent-grok-binary-xyz")
    with pytest.raises(GrokExecutableNotFoundError):
        client.run_text("hi")


@patch("stan_ai_client.grok.execute_command")
def test_long_prompt_uses_file(mock_exec: Mock) -> None:
    long_prompt = "x" * 5000
    mock_exec.return_value.stdout = "done"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    client.run_text(long_prompt)
    argv = mock_exec.call_args[0][0].argv
    assert "-p" not in argv
    assert "--prompt-file" in argv
    assert argv[argv.index("--prompt-file") + 1].endswith(".txt")


@patch("stan_ai_client.grok.execute_command")
def test_long_prompt_temp_files_are_per_prepared_command(mock_exec: Mock) -> None:
    mock_exec.return_value.stdout = "done"
    mock_exec.return_value.stderr = ""
    mock_exec.return_value.returncode = 0

    client = GrokClient()
    prepared_one, _ = client._prepare(
        "x" * 5000,
        output_format="plain",
        options=None,
    )
    prepared_two, _ = client._prepare(
        "y" * 5000,
        output_format="plain",
        options=None,
    )
    path_one = prepared_one.prompt_file_path
    path_two = prepared_two.prompt_file_path

    try:
        assert path_one is not None
        assert path_two is not None
        assert path_one != path_two
        assert os.path.exists(path_one)
        assert os.path.exists(path_two)

        client._execute(prepared_one)

        assert not os.path.exists(path_one)
        assert os.path.exists(path_two)
    finally:
        client._cleanup_tmp(path_one)
        client._cleanup_tmp(path_two)
