from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from typing import Any, Callable, Mapping, NoReturn, TypeVar, get_args, overload
from urllib.parse import unquote

from jsonschema.exceptions import ValidationError

from ._options import first_set, first_set_or
from ._network import (
    grok_trusted_error_texts,
    has_network_unavailable_evidence,
)
from ._retry import run_with_rate_limit_retry
from .exceptions import (
    GrokApprovalRequiredError,
    GrokCancelledError,
    GrokExecutableNotFoundError,
    GrokMalformedStructuredOutputError,
    GrokNetworkUnavailableError,
    GrokProcessError,
    GrokProtocolError,
    GrokRateLimitError,
    GrokStructuredOutputMissingError,
    GrokStructuredOutputValidationError,
    GrokTimeoutError,
    GrokUnclassifiedProviderError,
)
from .grok_parser import (
    GrokStructuredOutcome,
    classify_grok_structured_stdout,
    is_grok_cancelled_payload,
    is_grok_error_payload,
    is_grok_permission_cancellation,
    summarize_grok_error_text,
    try_parse_grok_json_payload,
)
from .rate_limits import is_grok_rate_limit_text, parse_rate_limit_info
from .provider_errors import _log_unclassified_provider_error
from .schema import StructuredSchema
from .transport import PreparedCommand, execute_command
from .types import (
    CommandMetadata,
    GrokEffort,
    GrokJsonPayload,
    GrokJsonRunResult,
    GrokPermissionMode,
    GrokRunOptions,
    GrokStructuredRunResult,
    RateLimitRetryPolicy,
    TextRunResult,
)

DEFAULT_LOGGER = logging.getLogger("stan_ai_client")
REDACTED_ARG_FLAGS = {
    "--system-prompt-override",
    "--resume",
    "-r",
    "--session-id",
    "-s",
}
JSON_SCHEMA_ARG_FLAG = "--json-schema"
PROMPT_FILE_THRESHOLD = 4096
GROK_MODEL = "grok-4.7"
GROK_EFFORTS = get_args(GrokEffort)
TRun = TypeVar("TRun")
TStructured = TypeVar("TStructured")


def _validate_grok_effort(effort: str | None) -> None:
    if effort is not None and effort not in GROK_EFFORTS:
        raise ValueError(
            f"{GROK_MODEL} does not support effort {effort!r}. Choose {', '.join(GROK_EFFORTS)}."
        )


@dataclass(frozen=True)
class ResolvedGrokRunOptions:
    cwd: str | Path | None
    model: str
    effort: GrokEffort | None
    timeout_seconds: float
    permission_mode: GrokPermissionMode | None
    session_id: str | None
    continue_last_session: bool
    fork_session: bool
    permission_allow_rules: tuple[str, ...] | None
    permission_deny_rules: tuple[str, ...] | None
    tools: tuple[str, ...] | None
    excluded_tools: tuple[str, ...] | None
    system_prompt: str | None
    add_dirs: tuple[str | Path, ...] | None
    max_turns: int | None
    extra_args: tuple[str, ...] | None
    env: Mapping[str, str] | None


@dataclass(frozen=True)
class PreparedGrokCommand(PreparedCommand):
    prompt_file_path: str | None = None


class GrokClient:
    def __init__(
        self,
        *,
        executable: str = "grok",
        default_model: str = GROK_MODEL,
        default_effort: GrokEffort | None = None,
        default_timeout_seconds: float = 120.0,
        default_options: GrokRunOptions | None = None,
        logger: logging.Logger | None = None,
        log_prompts: bool = False,
    ) -> None:
        self.executable = executable
        self.default_model = default_model
        self.default_effort = default_effort
        self.default_timeout_seconds = default_timeout_seconds
        self.default_options = default_options or GrokRunOptions()
        self.logger = logger or DEFAULT_LOGGER
        self.log_prompts = log_prompts

    def run_text(
        self,
        prompt: str,
        *,
        options: GrokRunOptions | None = None,
        rate_limit_policy: RateLimitRetryPolicy | None = None,
    ) -> TextRunResult:
        return self._run_with_rate_limit_policy(
            lambda: self._run_text_once(prompt, options=options),
            rate_limit_policy=rate_limit_policy,
        )

    def _run_text_once(self, prompt: str, *, options: GrokRunOptions | None = None) -> TextRunResult:
        prepared, effective = self._prepare(prompt, output_format="plain", options=options)
        self._log_start(prompt, output_format="plain", prepared=prepared, effective=effective)
        completed, metadata = self._execute(prepared)
        stdout = completed.stdout
        stderr = completed.stderr
        payload = self._stamp(try_parse_grok_json_payload(stdout), metadata)

        if completed.returncode != 0:
            raise self._build_process_error(
                metadata,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
            )

        if payload is not None and is_grok_error_payload(payload):
            raise self._build_process_error(
                metadata,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
            )

        result = TextRunResult(
            command=metadata,
            stdout=stdout,
            stderr=stderr,
            returncode=completed.returncode,
            text=stdout.strip(),
        )
        self._log_finish(
            output_format="plain",
            metadata=metadata,
            stdout=stdout,
            stderr=stderr,
            payload=None,
        )
        return result

    def run_json(
        self,
        prompt: str,
        *,
        options: GrokRunOptions | None = None,
        rate_limit_policy: RateLimitRetryPolicy | None = None,
    ) -> GrokJsonRunResult:
        return self._run_with_rate_limit_policy(
            lambda: self._run_json_once(prompt, options=options),
            rate_limit_policy=rate_limit_policy,
        )

    def _run_json_once(self, prompt: str, *, options: GrokRunOptions | None = None) -> GrokJsonRunResult:
        prepared, effective = self._prepare(prompt, output_format="json", options=options)
        self._log_start(prompt, output_format="json", prepared=prepared, effective=effective)
        completed, metadata, payload = self._execute_json(
            prepared,
            protocol_name="JSON mode",
            permission_mode=effective.permission_mode,
        )

        result = GrokJsonRunResult(
            command=metadata,
            stdout=completed.stdout,
            stderr=completed.stderr,
            returncode=completed.returncode,
            payload=payload,
        )
        self._log_finish(
            output_format="json",
            metadata=metadata,
            stdout=completed.stdout,
            stderr=completed.stderr,
            payload=payload,
        )
        return result

    def run_structured(
        self,
        prompt: str,
        *,
        schema: StructuredSchema[TStructured],
        options: GrokRunOptions | None = None,
        rate_limit_policy: RateLimitRetryPolicy | None = None,
    ) -> GrokStructuredRunResult[TStructured]:
        return self._run_with_rate_limit_policy(
            lambda: self._run_structured_once(prompt, schema=schema, options=options),
            rate_limit_policy=rate_limit_policy,
        )

    def _run_structured_once(
        self,
        prompt: str,
        *,
        schema: StructuredSchema[TStructured],
        options: GrokRunOptions | None = None,
    ) -> GrokStructuredRunResult[TStructured]:
        prepared, effective = self._prepare(
            prompt,
            output_format="json",
            options=options,
            json_schema=schema,
        )
        self._log_start(prompt, output_format="json", prepared=prepared, effective=effective)
        self.logger.debug("Grok structured mode enabled schema_validated_locally=True")

        completed, metadata = self._execute(prepared)
        stdout = completed.stdout
        stderr = completed.stderr

        if completed.returncode != 0:
            payload = self._stamp(try_parse_grok_json_payload(stdout), metadata)
            self._raise_if_approval_required(
                completed,
                metadata,
                payload=payload,
                permission_mode=effective.permission_mode,
            )
            raise self._build_process_error(
                metadata,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
            )

        outcome = classify_grok_structured_stdout(stdout)
        if outcome is None:
            error = self._build_json_protocol_error(
                metadata,
                stdout=stdout,
                stderr=stderr,
                protocol_name="structured mode",
            )
            self._log_protocol_error(error)
            raise error

        if outcome.kind == "error":
            payload = self._stamp(outcome.payload, metadata)
            # A raw schema value can reuse Grok's error-envelope keys. Keep the
            # established process-error behavior, but do not relay its text as
            # provider-owned approval evidence from this ambiguous zero-exit path.
            raise self._build_process_error(
                metadata,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
            )

        if outcome.kind != "validate" and outcome.candidates:
            validated = self._validate_failure_candidates(
                schema=schema,
                outcome=outcome,
                metadata=metadata,
            )
            if validated is not None:
                payload, structured_output = validated
                self.logger.debug("Grok null structuredOutput validation succeeded")
                return self._build_structured_result(
                    completed=completed,
                    metadata=metadata,
                    payload=payload,
                    structured_output=structured_output,
                )

        if outcome.kind != "validate" and outcome.explicit_raw_candidates:
            recovered = self._recover_raw_structured_output(
                schema=schema,
                outcome=outcome,
                completed=completed,
                metadata=metadata,
            )
            if recovered is not None:
                return recovered

        if outcome.kind != "validate":
            self._raise_structured_failure(
                outcome,
                completed=completed,
                metadata=metadata,
                permission_mode=effective.permission_mode,
            )

        payload, structured_output = self._validate_structured_candidates(
            schema=schema,
            outcome=outcome,
            completed=completed,
            metadata=metadata,
        )
        self.logger.debug("Grok structuredOutput validation succeeded")

        return self._build_structured_result(
            completed=completed,
            metadata=metadata,
            payload=payload,
            structured_output=structured_output,
        )

    def _recover_raw_structured_output(
        self,
        *,
        schema: StructuredSchema[TStructured],
        outcome: GrokStructuredOutcome,
        completed: CompletedProcess[str],
        metadata: CommandMetadata,
    ) -> GrokStructuredRunResult[TStructured] | None:
        """Accept a failing outcome's raw value when it is really the caller's schema object.

        Grok envelope fields are ordinary JSON keys, so a schema that models them
        yields a value the parser cannot tell apart from control metadata. Every
        failure outcome that carries an explicit raw candidate gets its one
        recovery attempt here, which keeps the failure kinds from drifting apart.
        """
        validated = self._validate_explicit_raw_candidate(
            schema=schema,
            outcome=outcome,
            metadata=metadata,
        )
        if validated is None:
            return None

        payload, structured_output = validated
        self.logger.debug("Grok raw structured output validation succeeded")
        return self._build_structured_result(
            completed=completed,
            metadata=metadata,
            payload=payload,
            structured_output=structured_output,
        )

    def _validate_failure_candidates(
        self,
        *,
        schema: StructuredSchema[TStructured],
        outcome: GrokStructuredOutcome,
        metadata: CommandMetadata,
    ) -> tuple[GrokJsonPayload, TStructured] | None:
        """Try ordinary values retained by an otherwise failing classification."""
        for candidate_payload, value in outcome.candidates:
            try:
                structured_output = schema.validate_response(value)
            except ValidationError:
                continue
            return self._stamp(candidate_payload, metadata), structured_output
        return None

    def _validate_explicit_raw_candidate(
        self,
        *,
        schema: StructuredSchema[TStructured],
        outcome: GrokStructuredOutcome,
        metadata: CommandMetadata,
    ) -> tuple[GrokJsonPayload, TStructured] | None:
        for candidate_payload, value in outcome.explicit_raw_candidates:
            try:
                structured_output = schema.validate_response(value)
            except ValidationError:
                continue
            if not self._schema_mentions_raw_value_keys(
                schema,
                value,
                recovery_keys=outcome.explicit_raw_recovery_keys,
            ):
                continue
            return self._stamp(candidate_payload, metadata), structured_output
        return None

    @staticmethod
    def _schema_mentions_raw_value_keys(
        schema: StructuredSchema[Any],
        value: Any,
        *,
        recovery_keys: frozenset[str] | None,
    ) -> bool:
        if not isinstance(value, dict):
            return False

        def branch_is_valid(branch: Any) -> bool:
            if _has_external_schema_ref(branch):
                return False
            try:
                return bool(
                    schema._validator.evolve(schema=branch).is_valid(value)  # noqa: SLF001
                )
            except Exception:
                # Raw recovery is a fail-closed ambiguity guard. The root schema
                # already validated; an unevaluated branch may still contain an
                # external or otherwise unresolvable reference, which must not
                # turn a control envelope into a success or a new client crash.
                return False

        mentioned_keys = _schema_instance_object_keys(
            schema.schema,
            root=schema.schema,
            instance=value,
            branch_is_valid=branch_is_valid,
        )
        if recovery_keys is None:
            return bool(mentioned_keys.intersection(value))

        # Cancellation recovery needs stronger evidence than other raw-envelope
        # escape hatches: modeling its signal alone must not let default
        # additional-properties behavior swallow the rest of a control envelope.
        return bool(mentioned_keys.intersection(recovery_keys)) and set(value).issubset(
            mentioned_keys
        )

    def _validate_structured_candidates(
        self,
        *,
        schema: StructuredSchema[TStructured],
        outcome: GrokStructuredOutcome,
        completed: CompletedProcess[str],
        metadata: CommandMetadata,
    ) -> tuple[GrokJsonPayload, TStructured]:
        first_error: ValidationError | None = None
        first_value: object | None = None
        for candidate_payload, value in outcome.candidates:
            try:
                structured_output = schema.validate_response(value)
            except ValidationError as exc:
                if first_error is None:
                    first_error = exc
                    first_value = value
                continue
            return self._stamp(candidate_payload, metadata), structured_output

        explicit_raw = self._validate_explicit_raw_candidate(
            schema=schema,
            outcome=outcome,
            metadata=metadata,
        )
        if explicit_raw is not None:
            return explicit_raw

        assert first_error is not None  # candidates is never empty in "validate" outcomes
        self._raise_structured_validation_error(
            schema_error=first_error,
            completed=completed,
            metadata=metadata,
            payload=self._stamp(outcome.payload, metadata),
            structured_output=first_value,
        )

    def _build_structured_result(
        self,
        *,
        completed: CompletedProcess[str],
        metadata: CommandMetadata,
        payload: GrokJsonPayload,
        structured_output: TStructured,
    ) -> GrokStructuredRunResult[TStructured]:
        result = GrokStructuredRunResult(
            command=metadata,
            stdout=completed.stdout,
            stderr=completed.stderr,
            returncode=completed.returncode,
            payload=payload,
            structured_output=structured_output,
        )
        self._log_finish(
            output_format="json",
            metadata=metadata,
            stdout=completed.stdout,
            stderr=completed.stderr,
            payload=payload,
        )
        return result

    def _raise_structured_failure(
        self,
        outcome: GrokStructuredOutcome,
        *,
        completed: CompletedProcess[str],
        metadata: CommandMetadata,
        permission_mode: GrokPermissionMode | None,
    ) -> NoReturn:
        """Raise the typed error for a structured outcome that yielded no value.

        Handles the "cancelled", "malformed" and "missing" kinds; "error" is
        raised as a process error before recovery is attempted, and "validate"
        never reaches here.
        """
        stdout = completed.stdout
        stderr = completed.stderr
        payload = self._stamp(outcome.payload, metadata)

        if outcome.kind == "cancelled":
            self._raise_if_approval_required(
                completed,
                metadata,
                payload=payload,
                permission_mode=permission_mode,
            )
            cancelled_error = self._build_cancelled_error(
                metadata,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
            )
            self._log_cancelled_error(cancelled_error)
            raise cancelled_error

        if outcome.kind == "malformed":
            detail = outcome.detail or "Grok returned malformed structured output"
            malformed_error = GrokMalformedStructuredOutputError(
                f"Grok structured output was malformed: {detail}",
                command=metadata,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
                detail=detail,
                json_value_count=outcome.json_value_count,
            )
            self._log_protocol_error(malformed_error)
            raise malformed_error

        self.logger.debug("Grok structuredOutput missing")
        missing_error = GrokStructuredOutputMissingError(
            "Grok did not return structuredOutput in structured mode",
            command=metadata,
            stdout=stdout,
            stderr=stderr,
            payload=payload,
        )
        self._log_protocol_error(missing_error)
        raise missing_error

    def _raise_structured_validation_error(
        self,
        *,
        schema_error: ValidationError,
        completed: CompletedProcess[str],
        metadata: CommandMetadata,
        payload: GrokJsonPayload,
        structured_output: object,
    ) -> NoReturn:
        self.logger.debug("Grok structuredOutput validation failed error=%s", schema_error.message)
        error = GrokStructuredOutputValidationError(
            f"Grok returned structured output that does not match the schema: {schema_error.message}",
            command=metadata,
            stdout=completed.stdout,
            stderr=completed.stderr,
            payload=payload,
            structured_output=structured_output,
        )
        self._log_protocol_error(error)
        raise error from schema_error

    def _run_with_rate_limit_policy(
        self,
        operation: Callable[[], TRun],
        *,
        rate_limit_policy: RateLimitRetryPolicy | None,
    ) -> TRun:
        return run_with_rate_limit_retry(
            operation,
            rate_limit_policy=rate_limit_policy,
            logger=self.logger,
            provider="Grok",
            rate_limit_error_type=GrokRateLimitError,
        )

    def _prepare(
        self,
        prompt: str,
        *,
        output_format: str,
        options: GrokRunOptions | None,
        json_schema: StructuredSchema[Any] | None = None,
    ) -> tuple[PreparedGrokCommand, ResolvedGrokRunOptions]:
        effective = self._resolve_options(options)
        argv: list[str] = [self.executable, "--no-auto-update"]

        if effective.session_id is not None and effective.continue_last_session:
            raise ValueError("GrokRunOptions cannot set both session_id and continue_last_session")

        if effective.session_id is not None:
            argv.extend(["--session-id", effective.session_id])
        elif effective.continue_last_session:
            argv.append("--continue")

        if effective.fork_session:
            argv.append("--fork-session")

        # Transparent prompt delivery
        prompt_file_path = None
        if len(prompt) > PROMPT_FILE_THRESHOLD:
            fd, tmp_path = tempfile.mkstemp(prefix="grok_prompt_", suffix=".txt", text=True)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(prompt)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
                raise
            argv.extend(["--prompt-file", tmp_path])
            prompt_file_path = tmp_path
        else:
            argv.extend(["-p", prompt])

        argv.extend(["--output-format", output_format])
        if json_schema is not None:
            argv.extend(["--json-schema", json_schema.cli_json])

        argv.extend(["--model", effective.model])
        if effective.effort is not None:
            argv.extend(["--effort", effective.effort])

        if effective.permission_allow_rules is not None:
            for rule in effective.permission_allow_rules:
                argv.extend(["--allow", rule])
        if effective.permission_deny_rules is not None:
            for rule in effective.permission_deny_rules:
                argv.extend(["--deny", rule])
        if effective.tools is not None:
            argv.extend(["--tools", ",".join(effective.tools)])
        if effective.excluded_tools is not None:
            argv.extend(["--disallowed-tools", ",".join(effective.excluded_tools)])
        if effective.permission_mode is not None:
            argv.extend(["--permission-mode", effective.permission_mode])
        if effective.system_prompt is not None:
            argv.extend(["--system-prompt-override", effective.system_prompt])
        if effective.max_turns is not None:
            argv.extend(["--max-turns", str(effective.max_turns)])
        if effective.extra_args is not None:
            argv.extend(effective.extra_args)

        input_text: str | None = None

        merged_env = os.environ.copy()
        if effective.env is not None:
            merged_env.update(effective.env)

        cwd = None if effective.cwd is None else str(effective.cwd)
        prepared = PreparedGrokCommand(
            argv=tuple(argv),
            cwd=cwd,
            timeout_seconds=effective.timeout_seconds,
            input_text=input_text,
            env=merged_env,
            prompt_file_path=prompt_file_path,
        )
        return prepared, effective

    def _execute(self, prepared: PreparedGrokCommand) -> tuple[CompletedProcess[str], CommandMetadata]:
        started_at = time.monotonic()
        tmp_path = prepared.prompt_file_path
        try:
            completed = execute_command(prepared)
        except FileNotFoundError as exc:
            if prepared.cwd is not None and exc.filename == prepared.cwd:
                metadata = CommandMetadata(
                    argv=prepared.argv,
                    cwd=prepared.cwd,
                    elapsed_ms=(time.monotonic() - started_at) * 1000,
                )
                self.logger.error("Grok working directory not found cwd=%s", prepared.cwd)
                raise GrokProcessError(
                    f"Grok working directory not found: {prepared.cwd}",
                    command=metadata,
                    returncode=127,
                    stdout="",
                    stderr="",
                    payload=None,
                ) from exc

            self.logger.error("Grok executable not found executable=%s", self.executable)
            raise GrokExecutableNotFoundError(self.executable) from exc
        except TimeoutExpired as exc:
            metadata = CommandMetadata(
                argv=prepared.argv,
                cwd=prepared.cwd,
                elapsed_ms=(time.monotonic() - started_at) * 1000,
            )
            self.logger.warning(
                "Grok run timed out timeout_seconds=%.1f cwd=%s argv=%s elapsed_ms=%.0f",
                prepared.timeout_seconds,
                prepared.cwd,
                _redact_argv(prepared.argv),
                metadata.elapsed_ms,
            )
            raise GrokTimeoutError(metadata, prepared.timeout_seconds) from exc
        finally:
            self._cleanup_tmp(tmp_path)

        metadata = CommandMetadata(
            argv=prepared.argv,
            cwd=prepared.cwd,
            elapsed_ms=(time.monotonic() - started_at) * 1000,
        )
        return completed, metadata

    def _cleanup_tmp(self, tmp_path: str | None) -> None:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
            except Exception as exc:
                self.logger.debug("Failed to cleanup grok prompt temp file %s: %s", tmp_path, exc)

    @overload
    def _stamp(self, payload: GrokJsonPayload, metadata: CommandMetadata) -> GrokJsonPayload: ...

    @overload
    def _stamp(self, payload: None, metadata: CommandMetadata) -> None: ...

    def _stamp(
        self,
        payload: GrokJsonPayload | None,
        metadata: CommandMetadata,
    ) -> GrokJsonPayload | None:
        """Attach the measured duration so every surfaced payload carries it."""
        if payload is None:
            return None
        return replace(payload, duration_ms=int(metadata.elapsed_ms))

    def _execute_json(
        self,
        prepared: PreparedGrokCommand,
        *,
        protocol_name: str,
        permission_mode: GrokPermissionMode | None,
    ) -> tuple[CompletedProcess[str], CommandMetadata, GrokJsonPayload]:
        completed, metadata = self._execute(prepared)
        stdout = completed.stdout
        stderr = completed.stderr
        payload = self._stamp(try_parse_grok_json_payload(stdout), metadata)
        self._raise_if_approval_required(
            completed,
            metadata,
            payload=payload,
            permission_mode=permission_mode,
        )

        if completed.returncode != 0:
            raise self._build_process_error(
                metadata,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
            )

        if payload is None:
            error = self._build_json_protocol_error(
                metadata,
                stdout=stdout,
                stderr=stderr,
                protocol_name=protocol_name,
            )
            self._log_protocol_error(error)
            raise error

        if is_grok_error_payload(payload):
            raise self._build_process_error(
                metadata,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
            )

        if is_grok_cancelled_payload(payload):
            cancelled_error = self._build_cancelled_error(
                metadata,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
            )
            self._log_cancelled_error(cancelled_error)
            raise cancelled_error

        return completed, metadata, payload

    def _raise_if_approval_required(
        self,
        completed: CompletedProcess[str],
        command: CommandMetadata,
        *,
        payload: GrokJsonPayload | None,
        permission_mode: GrokPermissionMode | None,
    ) -> None:
        if (
            permission_mode != "auto"
            or payload is None
            or not is_grok_permission_cancellation(payload)
        ):
            return

        approval_prompt = payload.text if payload.text is not None else ""
        self.logger.warning(
            "Grok run requires approval returncode=%d elapsed_ms=%.0f "
            "approval_prompt_chars=%d cancellation_category=%s",
            completed.returncode,
            command.elapsed_ms,
            len(approval_prompt),
            payload.cancellation_category,
        )
        raise GrokApprovalRequiredError(
            "Grok auto mode stopped with an action awaiting approval",
            approval_prompt=approval_prompt,
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            payload=payload,
        )

    def _build_cancelled_error(
        self,
        command: CommandMetadata,
        *,
        stdout: str,
        stderr: str,
        payload: GrokJsonPayload,
    ) -> GrokCancelledError:
        details = [f"stopReason={payload.stop_reason or 'unknown'}"]
        if payload.cancellation_category is not None:
            details.append(f"category={payload.cancellation_category}")
        return GrokCancelledError(
            f"Grok turn was cancelled ({', '.join(details)})",
            command=command,
            stdout=stdout,
            stderr=stderr,
            payload=payload,
        )

    def _log_cancelled_error(self, error: GrokCancelledError) -> None:
        self.logger.warning(
            "Grok turn cancelled returncode=%d elapsed_ms=%.0f "
            "stop_reason=%s cancellation_category=%s",
            error.returncode,
            error.command.elapsed_ms,
            error.stop_reason,
            error.cancellation_category,
        )

    def _build_process_error(
        self,
        command: CommandMetadata,
        *,
        returncode: int,
        stdout: str,
        stderr: str,
        payload: GrokJsonPayload | None,
    ) -> GrokProcessError:
        error_text = summarize_grok_error_text(payload=payload, stdout=stdout, stderr=stderr)
        trusted_texts = grok_trusted_error_texts(
            payload=payload,
            stdout=stdout,
            stderr=stderr,
        )
        rate_limit_text = next(
            (
                text
                for text in (error_text, *trusted_texts)
                if is_grok_rate_limit_text(text)
            ),
            None,
        )
        if rate_limit_text is not None:
            rate_limit = parse_rate_limit_info(rate_limit_text)
            self.logger.warning(
                "Grok run failed returncode=%d elapsed_ms=%.0f error=%s retry_after_seconds=%s reset_at=%s",
                returncode,
                command.elapsed_ms,
                rate_limit_text,
                rate_limit.retry_after_seconds,
                rate_limit.reset_at,
            )
            return GrokRateLimitError(
                rate_limit_text,
                command=command,
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
                payload=payload,
                rate_limit=rate_limit,
            )

        error_cls: type[GrokProcessError]
        if has_network_unavailable_evidence(trusted_texts):
            error_cls = GrokNetworkUnavailableError
            self.logger.warning(
                "Grok run failed returncode=%d elapsed_ms=%.0f network_unavailable=true error=%s",
                returncode,
                command.elapsed_ms,
                error_text,
            )
        else:
            error_cls = GrokUnclassifiedProviderError
            _log_unclassified_provider_error(
                self.logger, provider="grok", command=command,
                returncode=returncode, message=error_text,
            )
        return error_cls(
            error_text,
            command=command,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            payload=payload,
        )

    def _resolve_options(self, options: GrokRunOptions | None) -> ResolvedGrokRunOptions:
        override = options or GrokRunOptions()
        default = self.default_options
        model = first_set_or(override.model, default.model, default=self.default_model)
        effort = first_set(override.effort, default.effort)
        if effort is None:
            effort = self.default_effort
        if model != GROK_MODEL:
            raise ValueError(f"Unsupported Grok model {model!r}. Choose {GROK_MODEL}.")
        _validate_grok_effort(effort)

        extra_args = first_set(override.extra_args, default.extra_args)
        args = iter(extra_args or ())
        for arg in args:
            if arg == "--":
                break
            flag, equals, value = arg.partition("=")
            # -m takes a value and can follow the CLI's valueless short flags.
            if flag == "--model" or re.match(r"^-[chv]*m", flag):
                raise ValueError(
                    f"GrokClient already passes --model {GROK_MODEL}. "
                    "Remove the model flag from GrokRunOptions.extra_args."
                )
            if flag in {"--effort", "--reasoning-effort"}:
                _validate_grok_effort(value if equals else next(args, ""))
        return ResolvedGrokRunOptions(
            cwd=first_set(override.cwd, default.cwd),
            model=model,
            effort=effort,
            timeout_seconds=float(
                first_set_or(
                    override.timeout_seconds,
                    default.timeout_seconds,
                    default=self.default_timeout_seconds,
                )
            ),
            permission_mode=first_set(override.permission_mode, default.permission_mode),
            session_id=first_set(override.session_id, default.session_id),
            continue_last_session=first_set_or(
                override.continue_last_session, default.continue_last_session, default=False
            ),
            fork_session=first_set_or(
                override.fork_session, default.fork_session, default=False
            ),
            permission_allow_rules=first_set(
                override.permission_allow_rules, default.permission_allow_rules
            ),
            permission_deny_rules=first_set(
                override.permission_deny_rules, default.permission_deny_rules
            ),
            tools=first_set(override.tools, default.tools),
            excluded_tools=first_set(override.excluded_tools, default.excluded_tools),
            system_prompt=first_set(override.system_prompt, default.system_prompt),
            add_dirs=first_set(override.add_dirs, default.add_dirs),
            max_turns=first_set(override.max_turns, default.max_turns),
            extra_args=extra_args,
            env=first_set(override.env, default.env),
        )

    def _log_start(
        self,
        prompt: str,
        *,
        output_format: str,
        prepared: PreparedCommand,
        effective: ResolvedGrokRunOptions,
    ) -> None:
        self.logger.info(
            "Grok run starting output_format=%s model=%s effort=%s cwd=%s timeout_seconds=%.1f prompt_chars=%d resume=%s continue=%s fork=%s",
            output_format,
            effective.model,
            effective.effort,
            prepared.cwd,
            effective.timeout_seconds,
            len(prompt),
            effective.session_id is not None,
            effective.continue_last_session,
            effective.fork_session,
        )
        self.logger.debug(
            "Grok argv=%s",
            _redact_argv(prepared.argv),
        )
        if self.log_prompts:
            self.logger.debug("Grok prompt=%s", prompt)

    def _log_finish(
        self,
        *,
        output_format: str,
        metadata: CommandMetadata,
        stdout: str,
        stderr: str,
        payload: GrokJsonPayload | None,
    ) -> None:
        self.logger.info(
            "Grok run finished output_format=%s returncode=0 elapsed_ms=%.0f stdout_chars=%d stderr_chars=%d",
            output_format,
            metadata.elapsed_ms,
            len(stdout),
            len(stderr),
        )
        if payload is not None:
            self.logger.debug(
                "Grok payload session_id=%s stop_reason=%s has_structured=%s",
                payload.session_id,
                payload.stop_reason,
                payload.has_structured_output,
            )

    def _log_protocol_error(self, error: GrokProtocolError) -> None:
        self.logger.warning(
            "Grok protocol error elapsed_ms=%.0f error=%s",
            error.command.elapsed_ms,
            str(error),
        )

    def _build_json_protocol_error(
        self,
        command: CommandMetadata,
        *,
        stdout: str,
        stderr: str,
        protocol_name: str,
    ) -> GrokProtocolError:
        if not stdout.strip():
            return GrokProtocolError(
                f"Grok returned empty output in {protocol_name}",
                command=command,
                stdout=stdout,
                stderr=stderr,
            )

        return GrokProtocolError(
            f"Grok returned non-JSON output in {protocol_name} "
            f"({len(stdout)} stdout characters captured on the exception)",
            command=command,
            stdout=stdout,
            stderr=stderr,
        )


def _schema_instance_object_keys(
    schema: Any,
    *,
    root: dict[str, Any],
    instance: dict[str, Any],
    branch_is_valid: Callable[[Any], bool],
    seen: frozenset[int] | None = None,
) -> set[str]:
    """Collect keys declared along schema branches that validate this instance."""
    if not isinstance(schema, dict):
        return set()

    visited = seen if seen is not None else frozenset()
    identity = id(schema)
    if identity in visited:
        return set()
    visited = visited | {identity}

    keys: set[str] = set()
    properties = schema.get("properties")
    if isinstance(properties, dict):
        keys.update(key for key in properties if isinstance(key, str))

    required = schema.get("required")
    if isinstance(required, list):
        keys.update(key for key in required if isinstance(key, str))

    pattern_properties = schema.get("patternProperties")
    if isinstance(pattern_properties, dict):
        for pattern in pattern_properties:
            if not isinstance(pattern, str):
                continue
            try:
                compiled_pattern = re.compile(pattern)
            except re.error:
                continue
            keys.update(key for key in instance if compiled_pattern.search(key))

    referenced = _resolve_local_schema_ref(root, schema.get("$ref"))
    if referenced is not None:
        keys.update(
            _schema_instance_object_keys(
                referenced,
                root=root,
                instance=instance,
                branch_is_valid=branch_is_valid,
                seen=visited,
            )
        )

    for keyword in ("allOf", "anyOf", "oneOf"):
        branches = schema.get(keyword)
        if isinstance(branches, list):
            for branch in branches:
                if branch_is_valid(branch):
                    keys.update(
                        _schema_instance_object_keys(
                            branch,
                            root=root,
                            instance=instance,
                            branch_is_valid=branch_is_valid,
                            seen=visited,
                        )
                    )

    conditional = schema.get("if")
    if conditional is not None and ("then" in schema or "else" in schema):
        condition_matches = branch_is_valid(conditional)
        if condition_matches:
            keys.update(
                _schema_instance_object_keys(
                    conditional,
                    root=root,
                    instance=instance,
                    branch_is_valid=branch_is_valid,
                    seen=visited,
                )
            )
        selected = schema.get("then" if condition_matches else "else")
        if selected is not None and branch_is_valid(selected):
            keys.update(
                _schema_instance_object_keys(
                    selected,
                    root=root,
                    instance=instance,
                    branch_is_valid=branch_is_valid,
                    seen=visited,
                )
            )

    dependent_schemas = schema.get("dependentSchemas")
    if isinstance(dependent_schemas, dict):
        for key, dependent_schema in dependent_schemas.items():
            if not isinstance(key, str) or key not in instance:
                continue
            keys.add(key)
            if branch_is_valid(dependent_schema):
                keys.update(
                    _schema_instance_object_keys(
                        dependent_schema,
                        root=root,
                        instance=instance,
                        branch_is_valid=branch_is_valid,
                        seen=visited,
                    )
                )

    dependent_required = schema.get("dependentRequired")
    if isinstance(dependent_required, dict):
        for key, dependencies in dependent_required.items():
            if not isinstance(key, str) or key not in instance:
                continue
            keys.add(key)
            if isinstance(dependencies, list):
                keys.update(key for key in dependencies if isinstance(key, str))

    return keys


def _has_external_schema_ref(schema: Any) -> bool:
    """Whether a schema fragment could require fetching a non-local resource."""
    if isinstance(schema, dict):
        for keyword in ("$ref", "$dynamicRef", "$recursiveRef"):
            ref = schema.get(keyword)
            if isinstance(ref, str) and not ref.startswith("#"):
                return True
        return any(_has_external_schema_ref(value) for value in schema.values())
    if isinstance(schema, list):
        return any(_has_external_schema_ref(value) for value in schema)
    return False


def _resolve_local_schema_ref(root: dict[str, Any], ref: Any) -> Any | None:
    """Resolve a local JSON Pointer ref without fetching external schema resources."""
    if ref == "#":
        return root
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None

    target: Any = root
    for encoded_token in ref[2:].split("/"):
        token = unquote(encoded_token).replace("~1", "/").replace("~0", "~")
        if not isinstance(target, dict) or token not in target:
            return None
        target = target[token]
    return target


def _redact_argv(argv: tuple[str, ...]) -> tuple[str, ...]:
    redacted: list[str] = []
    replacement_for_next: str | None = None
    for index, value in enumerate(argv):
        if replacement_for_next is not None:
            redacted.append(replacement_for_next)
            replacement_for_next = None
            continue
        if value in REDACTED_ARG_FLAGS:
            redacted.append(value)
            replacement_for_next = "<redacted>"
            continue
        if value == JSON_SCHEMA_ARG_FLAG:
            redacted.append(value)
            replacement_for_next = "<json-schema>"
            continue
        if value in ("-p", "--prompt-file") and index + 1 < len(argv):
            redacted.append(value)
            replacement_for_next = "<prompt>"
            continue
        redacted.append(value)
    return tuple(redacted)
