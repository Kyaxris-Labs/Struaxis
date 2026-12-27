"""Anthropic Message Batches API provider.

Endpoint flow (base URL ``https://api.anthropic.com/v1``):

* submit: ``POST /v1/messages/batches`` with
  ``{"requests": [{"custom_id": ..., "params": {...}}]}``;
* get: ``GET /v1/messages/batches/{message_batch_id}``;
* results: ``GET /v1/messages/batches/{message_batch_id}/results`` (JSONL);
* cancel: ``POST /v1/messages/batches/{message_batch_id}/cancel``.

System-role messages are moved into the top-level ``system`` parameter because
the Messages API expects system prompts outside ``messages``. Authentication uses
``x-api-key`` plus ``anthropic-version``.

Reference: https://platform.claude.com/docs/en/build-with-claude/batch-processing
and https://platform.claude.com/docs/en/api/messages/batches/create (retrieved 2026-12-27).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

from struaxis.adapters.batch.base import (
    BatchConfigError,
    BatchError,
    BatchJob,
    BatchProvider,
    BatchRequest,
    BatchResult,
    BatchValidationError,
    _format_error_value,
    _non_negative_int,
    _response_text,
    normalize_status,
)

_DEFAULT_VERSION = "2026-10-21"
_ANTHROPIC_CUSTOM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_MISSING = object()


def _anthropic_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt = _non_negative_int(raw.get("input_tokens"))
    completion = _non_negative_int(raw.get("output_tokens"))
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _anthropic_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if (
                isinstance(block, Mapping)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                parts.append(block["text"])
        return "".join(parts)
    return None


def _optional_timestamp(value: Any) -> str | int | float | None:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return value
    return None


def _normalize_system_blocks(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    if isinstance(value, list):
        blocks: list[dict[str, Any]] = []
        for block in value:
            if isinstance(block, str):
                blocks.append({"type": "text", "text": block})
            elif isinstance(block, Mapping):
                blocks.append(copy.deepcopy(dict(block)))
            else:
                raise BatchValidationError("system must be a string or list of content blocks")
        return blocks
    raise BatchValidationError("system must be a string or list of content blocks")


class AnthropicBatchProvider(BatchProvider):
    """Anthropic Message Batches client.

    ``model`` and ``max_tokens`` may be configured here or overridden per request
    in ``params``. ``max_tokens`` must be an integer >= 1 (Anthropic does not
    support ``max_tokens: 0`` inside batches). ``default_params`` are merged under
    each request's ``params``.
    """

    provider_name = "anthropic"
    default_max_requests = 100_000

    def __init__(
        self,
        *,
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str = "https://api.anthropic.com/v1",
        anthropic_version: str = _DEFAULT_VERSION,
        model: str | None = None,
        max_tokens: int = 1024,
        default_params: Mapping[str, Any] | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        max_requests: int | None = None,
        max_result_lines: int = 100_000,
        client: Any = None,
        environ: Mapping[str, str] | None = None,
        sleep: Any = None,
        monotonic: Any = None,
        ledger: Any = None,
        run_id: str | None = None,
        node_name: str | None = None,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
        budget: Any = None,
    ) -> None:
        super().__init__(
            api_key_env=api_key_env,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            backoff_base=backoff_base,
            backoff_max=backoff_max,
            max_requests=max_requests,
            max_result_lines=max_result_lines,
            client=client,
            environ=environ,
            sleep=sleep,
            monotonic=monotonic,
            ledger=ledger,
            run_id=run_id,
            node_name=node_name,
            input_cost_per_million=input_cost_per_million,
            output_cost_per_million=output_cost_per_million,
            budget=budget,
        )
        if not isinstance(anthropic_version, str) or not anthropic_version.strip():
            raise BatchConfigError("anthropic_version must be a non-empty string")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise BatchConfigError("model must be a non-empty string or None")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise BatchConfigError("max_tokens must be an integer >= 1")
        if default_params is not None and not isinstance(default_params, Mapping):
            raise BatchConfigError("default_params must be a mapping")
        try:
            copied_params = copy.deepcopy(dict(default_params or {}))
        except Exception:
            raise BatchConfigError("default_params must be copyable") from None
        self.anthropic_version = anthropic_version.strip()
        self.model = model.strip() if isinstance(model, str) else None
        self.max_tokens = max_tokens
        self.default_params: dict[str, Any] = copied_params

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(provider={self.provider_name!r}, "
            f"api_key_env={self.api_key_env!r}, base_url={self.base_url!r}, "
            f"anthropic_version={self.anthropic_version!r}, model={self.model!r}, "
            f"max_tokens={self.max_tokens!r}, timeout={self.timeout!r})"
        )

    def _validate_custom_id(self, custom_id: str, index: int) -> None:
        if not _ANTHROPIC_CUSTOM_ID_RE.fullmatch(custom_id):
            raise BatchValidationError(
                f"requests[{index}].custom_id must match ^[a-zA-Z0-9_-]{{1,64}}$ "
                "for Anthropic batches"
            )

    def _auth_headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": self.anthropic_version,
        }

    @staticmethod
    def _convert_messages(
        messages: Sequence[Mapping[str, Any]], existing_system: Any
    ) -> tuple[list[dict[str, Any]], Any]:
        conversation: list[dict[str, Any]] = []
        system_blocks: list[dict[str, Any]] = []
        system_had_block_list = False
        for index, message in enumerate(messages):
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                if isinstance(content, str):
                    system_blocks.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    system_had_block_list = True
                    for block in content:
                        if isinstance(block, str):
                            system_blocks.append({"type": "text", "text": block})
                        elif isinstance(block, Mapping):
                            system_blocks.append(copy.deepcopy(dict(block)))
                        else:
                            raise BatchValidationError(
                                f"messages[{index}] system content blocks must be strings "
                                "or mappings"
                            )
                else:
                    raise BatchValidationError(
                        f"messages[{index}] system content must be a string or list of "
                        "content blocks"
                    )
            elif role in ("user", "assistant"):
                if isinstance(content, str):
                    pass
                elif isinstance(content, list):
                    for block in content:
                        if not isinstance(block, (str, Mapping)):
                            raise BatchValidationError(
                                f"messages[{index}] content blocks must be strings or mappings"
                            )
                else:
                    raise BatchValidationError(
                        f"messages[{index}] content must be a string or list of content blocks"
                    )
                conversation.append({"role": role, "content": copy.deepcopy(content)})
            else:
                raise BatchValidationError(
                    f"messages[{index}] has unsupported role {role!r} for Anthropic messages"
                )

        if not conversation:
            raise BatchValidationError(
                "Anthropic batch request must contain at least one user or assistant message"
            )

        if existing_system is None:
            if not system_blocks:
                return conversation, None
            if (
                len(system_blocks) == 1
                and not system_had_block_list
                and system_blocks[0].get("type") == "text"
                and isinstance(system_blocks[0].get("text"), str)
            ):
                return conversation, system_blocks[0]["text"]
            return conversation, system_blocks

        merged = _normalize_system_blocks(existing_system)
        if not system_blocks:
            # Preserve the caller-supplied system string/list when no system-role
            # messages need to be merged into it.
            return conversation, copy.deepcopy(existing_system)
        return conversation, merged + system_blocks

    def _build_entry(self, request: BatchRequest) -> dict[str, Any]:
        params = copy.deepcopy(dict(self.default_params))
        params.update(copy.deepcopy(dict(request.params)))
        params.pop("messages", None)

        raw_model = params.pop("model", _MISSING)
        if raw_model is _MISSING:
            if self.model is None:
                raise BatchConfigError(
                    "model is required in request params or provider config"
                )
            model = self.model
        else:
            if not isinstance(raw_model, str) or not raw_model.strip():
                raise BatchValidationError(
                    f"request {request.custom_id!r} needs a non-empty string model"
                )
            model = raw_model

        raw_max_tokens = params.pop("max_tokens", _MISSING)
        if raw_max_tokens is _MISSING:
            max_tokens = self.max_tokens
        else:
            if (
                isinstance(raw_max_tokens, bool)
                or not isinstance(raw_max_tokens, int)
                or raw_max_tokens < 1
            ):
                raise BatchValidationError(
                    f"request {request.custom_id!r} max_tokens must be an integer >= 1"
                )
            max_tokens = raw_max_tokens

        if params.get("stream") is True:
            raise BatchValidationError(
                f"streaming is not supported for batch request {request.custom_id!r}"
            )

        existing_system = params.pop("system", None)
        conversation, system = self._convert_messages(request.messages, existing_system)
        if system is not None:
            params["system"] = system
        params["model"] = model
        params["max_tokens"] = max_tokens
        params["messages"] = conversation
        return {"custom_id": request.custom_id, "params": params}

    def submit(  # type: ignore[override]
        self,
        requests: Iterable[BatchRequest],
        *,
        estimated_cost_usd: float | None = None,
    ) -> BatchJob:
        items = self._validate_requests(requests)
        entries = [self._build_entry(request) for request in items]
        body = {"requests": entries}
        self._ensure_json_serializable(body, context="Anthropic batch payload")
        models = {
            entry["params"]["model"]
            for entry in entries
            if isinstance(entry.get("params"), Mapping)
            and isinstance(entry["params"].get("model"), str)
        }
        if len(models) == 1:
            batch_model: str | None = next(iter(models))
        elif len(models) > 1:
            batch_model = self.model or sorted(models)[0]
        else:
            batch_model = self.model
        self._preflight_budget(
            requests=len(items), estimated_cost_usd=estimated_cost_usd
        )

        api_key = self._read_api_key()
        secrets = (api_key,)
        response = self._request(
            "POST",
            "messages/batches",
            headers=self._auth_headers(api_key),
            json_body=body,
            secrets=secrets,
            context="batch create",
        )
        payload = self._json_object(response, context="batch create", secrets=secrets)
        job = self._parse_job(payload, secrets=secrets)
        self._note_submitted(
            job,
            custom_ids=[item.custom_id for item in items],
            model=batch_model,
            request_count=len(items),
        )
        return job

    def get(self, batch_id: str | None = None) -> BatchJob:
        batch_id = self._resolve_batch_id(batch_id)
        api_key = self._read_api_key()
        secrets = (api_key,)
        response = self._request(
            "GET",
            f"messages/batches/{quote(batch_id, safe='')}",
            headers=self._auth_headers(api_key),
            secrets=secrets,
            context="batch retrieve",
        )
        payload = self._json_object(response, context="batch retrieve", secrets=secrets)
        job = self._parse_job(payload, secrets=secrets)
        self._note_job(job)
        return job

    def cancel(self, batch_id: str | None = None) -> BatchJob:
        batch_id = self._resolve_batch_id(batch_id)
        api_key = self._read_api_key()
        secrets = (api_key,)
        response = self._request(
            "POST",
            f"messages/batches/{quote(batch_id, safe='')}/cancel",
            headers=self._auth_headers(api_key),
            secrets=secrets,
            context="batch cancel",
        )
        payload = self._json_object(response, context="batch cancel", secrets=secrets)
        job = self._parse_job(payload, secrets=secrets)
        self._note_job(job)
        return job

    def results(self, batch_id: str | None = None) -> list[BatchResult]:
        batch_id = self._resolve_batch_id(batch_id)
        job = self.get(batch_id)
        self._require_completed(job)

        api_key = self._read_api_key()
        secrets = (api_key,)
        response = self._request(
            "GET",
            f"messages/batches/{quote(batch_id, safe='')}/results",
            headers=self._auth_headers(api_key),
            secrets=secrets,
            context="batch results",
        )
        rows = self._parse_jsonl(
            _response_text(response), context="batch results", secrets=secrets
        )
        results = [self._parse_result_line(row, secrets=secrets) for row in rows]
        self._record_results_usage(job, results)
        return results

    def _parse_job(self, payload: Mapping[str, Any], *, secrets: Sequence[str]) -> BatchJob:
        raw = dict(payload)
        batch_id = raw.get("id")
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise BatchError("anthropic batch payload is missing a valid 'id'")
        raw_status = raw.get("processing_status")
        if not isinstance(raw_status, str) or not raw_status.strip():
            raise BatchError(
                "anthropic batch payload is missing a valid 'processing_status'"
            )
        raw_status = raw_status.strip()

        raw_counts = raw.get("request_counts")
        if not isinstance(raw_counts, Mapping):
            raw_counts = {}
        processing = _non_negative_int(raw_counts.get("processing"))
        succeeded = _non_negative_int(raw_counts.get("succeeded"))
        errored = _non_negative_int(raw_counts.get("errored"))
        canceled = _non_negative_int(raw_counts.get("canceled")) + _non_negative_int(
            raw_counts.get("cancelled")
        )
        expired = _non_negative_int(raw_counts.get("expired"))
        provider_counts = {
            "processing": processing,
            "succeeded": succeeded,
            "errored": errored,
            "canceled": canceled,
            "expired": expired,
        }
        counts = {
            "total": processing + succeeded + errored + canceled + expired,
            "completed": succeeded,
            "failed": errored,
            "processing": processing,
            "canceled": canceled,
            "expired": expired,
        }
        summary = None
        if raw.get("error") is not None:
            summary = _format_error_value(raw.get("error"), secrets)

        return BatchJob(
            batch_id=batch_id.strip(),
            status=normalize_status(raw_status, "anthropic", request_counts=provider_counts),
            provider=self.provider_name,
            request_counts=counts,
            output_file_id=None,
            error_file_id=None,
            canceled_at=_optional_timestamp(raw.get("cancel_initiated_at")),
            expires_at=_optional_timestamp(raw.get("expires_at")),
            raw_status=raw_status,
            error=summary,
            raw=raw,
        )

    def _parse_result_line(
        self, line: Mapping[str, Any], *, secrets: Sequence[str]
    ) -> BatchResult:
        raw = dict(line)
        custom_id = raw.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id.strip():
            raise BatchError("anthropic batch result line is missing a valid 'custom_id'")
        custom_id = custom_id.strip()
        result = raw.get("result")
        if not isinstance(result, Mapping):
            raise BatchError(f"anthropic batch result for {custom_id!r} is missing 'result'")
        result_type = result.get("type")
        if result_type == "succeeded":
            message = result.get("message")
            if not isinstance(message, Mapping):
                raise BatchError(
                    f"anthropic batch result for {custom_id!r} is missing a 'message' object"
                )
            content = _anthropic_text(message.get("content"))
            raw_stop = message.get("stop_reason")
            finish_reason = raw_stop if isinstance(raw_stop, str) else None
            return BatchResult(
                custom_id=custom_id,
                content=content,
                finish_reason=finish_reason,
                usage=_anthropic_usage(message.get("usage")),
                raw=raw,
            )
        if result_type == "errored":
            error_text = _format_error_value(
                result.get("error"), secrets, fallback="request errored"
            )
            return BatchResult(custom_id=custom_id, error=error_text, raw=raw)
        if result_type == "canceled":
            return BatchResult(custom_id=custom_id, error="request canceled", raw=raw)
        if result_type == "expired":
            return BatchResult(custom_id=custom_id, error="request expired", raw=raw)
        raise BatchError(
            f"anthropic batch result for {custom_id!r} has unknown result type {result_type!r}"
        )
