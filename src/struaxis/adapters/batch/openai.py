"""OpenAI-compatible Batch API provider.

Implements the documented Batch API flow:

1. upload a JSONL request file with ``POST /v1/files`` (``purpose=batch``);
2. create a batch with ``POST /v1/batches`` (``input_file_id``, ``endpoint``,
   ``completion_window``, optional ``metadata``);
3. poll ``GET /v1/batches/{batch_id}``;
4. download ``GET /v1/files/{output_file_id}/content`` (and the error file when
   ``error_file_id`` is present) and parse each JSONL line;
5. cancel with ``POST /v1/batches/{batch_id}/cancel``.

Reference: https://platform.openai.com/docs/guides/batch and
https://platform.openai.com/docs/api-reference/batches (retrieved 2026-12-27).
"""

from __future__ import annotations

import copy
import json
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
    _collapse_redacted,
    _format_error_value,
    _non_negative_int,
    _response_text,
    normalize_status,
)

_DEFAULT_ENDPOINT = "/v1/chat/completions"
_DEFAULT_COMPLETION_WINDOW = "24h"
_MISSING = object()


def _extract_content(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "".join(parts)
    return None


def _openai_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt = _non_negative_int(raw.get("prompt_tokens"))
    completion = _non_negative_int(raw.get("completion_tokens"))
    total_raw = raw.get("total_tokens")
    if isinstance(total_raw, int) and not isinstance(total_raw, bool) and total_raw >= 0:
        total = total_raw
    else:
        total = prompt + completion
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def _optional_timestamp(value: Any) -> str | int | float | None:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return value
    return None


def _optional_id(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


class OpenAIBatchProvider(BatchProvider):
    """OpenAI-compatible batch client for ``/v1/chat/completions`` batch jobs.

    ``model`` may be configured here or supplied per request in ``params["model"]``.
    ``default_params`` are merged under each request's ``params``; ``model`` and
    ``messages`` are always taken from the resolved model and request messages.
    """

    provider_name = "openai"
    default_max_requests = 50_000

    def __init__(
        self,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        endpoint: str = _DEFAULT_ENDPOINT,
        completion_window: str = _DEFAULT_COMPLETION_WINDOW,
        model: str | None = None,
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
        if not isinstance(endpoint, str) or not endpoint.strip() or not endpoint.startswith("/"):
            raise BatchConfigError("endpoint must be a non-empty path starting with '/'")
        if not isinstance(completion_window, str) or not completion_window.strip():
            raise BatchConfigError("completion_window must be a non-empty string")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise BatchConfigError("model must be a non-empty string or None")
        if default_params is not None and not isinstance(default_params, Mapping):
            raise BatchConfigError("default_params must be a mapping")
        try:
            copied_params = copy.deepcopy(dict(default_params or {}))
        except Exception:
            raise BatchConfigError("default_params must be copyable") from None
        self.endpoint = endpoint.strip()
        self.completion_window = completion_window.strip()
        self.model = model.strip() if isinstance(model, str) else None
        self.default_params: dict[str, Any] = copied_params

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(provider={self.provider_name!r}, "
            f"api_key_env={self.api_key_env!r}, base_url={self.base_url!r}, "
            f"endpoint={self.endpoint!r}, completion_window={self.completion_window!r}, "
            f"model={self.model!r}, timeout={self.timeout!r})"
        )

    def _auth_headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}"}

    def _build_body(self, request: BatchRequest) -> dict[str, Any]:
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
        body: dict[str, Any] = {
            **params,
            "model": model,
            "messages": copy.deepcopy(list(request.messages)),
        }
        if body.get("stream") is True:
            raise BatchValidationError(
                f"streaming is not supported for batch request {request.custom_id!r}"
            )
        return body

    def _encode_jsonl(self, requests: Sequence[BatchRequest]) -> bytes:
        lines: list[str] = []
        batch_model: str | None = None
        for request in requests:
            body = self._build_body(request)
            model = body["model"]
            if batch_model is None:
                batch_model = model
            elif model != batch_model:
                raise BatchValidationError(
                    "all requests in an OpenAI batch must use the same model "
                    "(one model per input file)"
                )
            row = {
                "custom_id": request.custom_id,
                "method": "POST",
                "url": self.endpoint,
                "body": body,
            }
            try:
                lines.append(json.dumps(row, separators=(",", ":"), ensure_ascii=False))
            except (TypeError, ValueError):
                raise BatchValidationError(
                    f"params for request {request.custom_id!r} must be JSON serializable"
                ) from None
        return ("\n".join(lines) + "\n").encode("utf-8")

    def submit(  # type: ignore[override]
        self,
        requests: Iterable[BatchRequest],
        *,
        metadata: Mapping[str, str] | None = None,
        estimated_cost_usd: float | None = None,
    ) -> BatchJob:
        items = self._validate_requests(requests)
        jsonl = self._encode_jsonl(items)
        if metadata is not None:
            if not isinstance(metadata, Mapping) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in metadata.items()
            ):
                raise BatchValidationError(
                    "metadata must be a mapping of string keys to string values"
                )
            metadata_copy: dict[str, str] | None = dict(metadata)
        else:
            metadata_copy = None
        batch_model: str | None = None
        try:
            first_line = json.loads(jsonl.split(b"\n", 1)[0])
            first_body = first_line.get("body") if isinstance(first_line, Mapping) else None
            if isinstance(first_body, Mapping) and isinstance(first_body.get("model"), str):
                batch_model = first_body["model"]
        except Exception:
            batch_model = None
        self._preflight_budget(
            requests=len(items), estimated_cost_usd=estimated_cost_usd
        )

        api_key = self._read_api_key()
        secrets = (api_key,)
        headers = self._auth_headers(api_key)

        upload_response = self._request(
            "POST",
            "files",
            headers=headers,
            files={"file": ("batch.jsonl", jsonl, "application/jsonl")},
            data={"purpose": "batch"},
            secrets=secrets,
            context="file upload",
        )
        upload_payload = self._json_object(
            upload_response, context="file upload", secrets=secrets
        )
        file_id = upload_payload.get("id")
        if not isinstance(file_id, str) or not file_id.strip():
            raise BatchError("openai file upload response is missing a valid 'id'")

        create_body: dict[str, Any] = {
            "input_file_id": file_id.strip(),
            "endpoint": self.endpoint,
            "completion_window": self.completion_window,
        }
        if metadata_copy is not None:
            create_body["metadata"] = metadata_copy
        create_response = self._request(
            "POST",
            "batches",
            headers=headers,
            json_body=create_body,
            secrets=secrets,
            context="batch create",
        )
        payload = self._json_object(create_response, context="batch create", secrets=secrets)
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
            f"batches/{quote(batch_id, safe='')}",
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
            f"batches/{quote(batch_id, safe='')}/cancel",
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
        headers = self._auth_headers(api_key)
        results: list[BatchResult] = []
        for file_id, label in (
            (job.output_file_id, "batch output"),
            (job.error_file_id, "batch error output"),
        ):
            if not file_id:
                continue
            response = self._request(
                "GET",
                f"files/{quote(file_id, safe='')}/content",
                headers=headers,
                secrets=secrets,
                context=f"{label} download",
            )
            rows = self._parse_jsonl(_response_text(response), context=label, secrets=secrets)
            for row in rows:
                results.append(self._parse_result_line(row, secrets=secrets))
        self._record_results_usage(job, results)
        return results

    def _parse_job(self, payload: Mapping[str, Any], *, secrets: Sequence[str]) -> BatchJob:
        raw = dict(payload)
        batch_id = raw.get("id")
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise BatchError("openai batch payload is missing a valid 'id'")
        raw_status = raw.get("status")
        if not isinstance(raw_status, str) or not raw_status.strip():
            raise BatchError("openai batch payload is missing a valid 'status'")
        raw_status = raw_status.strip()

        counts: dict[str, int] = {}
        raw_counts = raw.get("request_counts")
        if isinstance(raw_counts, Mapping):
            completed = _non_negative_int(raw_counts.get("completed"))
            failed = _non_negative_int(raw_counts.get("failed"))
            if "total" in raw_counts:
                total = _non_negative_int(raw_counts.get("total"))
            else:
                total = completed + failed
            counts = {"total": total, "completed": completed, "failed": failed}

        canceled_raw = raw.get("cancelled_at")
        if canceled_raw is None:
            canceled_raw = raw.get("canceled_at")
        summary = self._summarize_errors(raw.get("errors"), secrets)
        if summary is None and raw.get("error") is not None:
            summary = _format_error_value(raw.get("error"), secrets)

        return BatchJob(
            batch_id=batch_id.strip(),
            status=normalize_status(raw_status, "openai"),
            provider=self.provider_name,
            request_counts=counts,
            output_file_id=_optional_id(raw.get("output_file_id")),
            error_file_id=_optional_id(raw.get("error_file_id")),
            canceled_at=_optional_timestamp(canceled_raw),
            expires_at=_optional_timestamp(raw.get("expires_at")),
            raw_status=raw_status,
            error=summary,
            raw=raw,
        )

    @staticmethod
    def _summarize_errors(errors: Any, secrets: Sequence[str]) -> str | None:
        if errors is None:
            return None
        if isinstance(errors, Mapping):
            data = errors.get("data")
            candidates = data if isinstance(data, list) else [errors]
        elif isinstance(errors, list):
            candidates = errors
        else:
            return _format_error_value(errors, secrets)
        parts: list[str] = []
        for item in candidates[:5]:
            text = _format_error_value(item, secrets)
            if text:
                parts.append(text)
        if not parts:
            return None
        return _collapse_redacted("; ".join(parts), secrets)

    def _parse_result_line(
        self, line: Mapping[str, Any], *, secrets: Sequence[str]
    ) -> BatchResult:
        raw = dict(line)
        custom_id = raw.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id.strip():
            raise BatchError("openai batch result line is missing a valid 'custom_id'")
        custom_id = custom_id.strip()

        error_value = raw.get("error")
        if error_value is not None:
            error_text = _format_error_value(
                error_value, secrets, fallback="batch request failed"
            )
            return BatchResult(custom_id=custom_id, error=error_text, raw=raw)

        response = raw.get("response")
        if response is None:
            raise BatchError(
                f"openai batch result for {custom_id!r} has neither 'response' nor 'error'"
            )
        if not isinstance(response, Mapping):
            raise BatchError(f"openai batch result for {custom_id!r} has a malformed 'response'")

        status_code = response.get("status_code")
        body = response.get("body")
        if (
            isinstance(status_code, int)
            and not isinstance(status_code, bool)
            and status_code != 200
        ):
            error_text = _format_error_value(
                body, secrets, fallback=f"HTTP {status_code}"
            ) or f"HTTP {status_code}"
            return BatchResult(custom_id=custom_id, error=error_text, raw=raw)
        if not isinstance(body, Mapping):
            raise BatchError(
                f"openai batch result for {custom_id!r} is missing a response body object"
            )
        if body.get("error") is not None and not body.get("choices"):
            error_text = _format_error_value(
                body.get("error"), secrets, fallback="request failed"
            )
            return BatchResult(custom_id=custom_id, error=error_text, raw=raw)

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise BatchError(
                f"openai batch result for {custom_id!r} is missing a non-empty 'choices' list"
            )
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise BatchError(f"openai batch result for {custom_id!r} is missing choice 'message'")
        content = _extract_content(message.get("content"))
        raw_finish = choice.get("finish_reason")
        finish_reason = raw_finish if isinstance(raw_finish, str) else None
        return BatchResult(
            custom_id=custom_id,
            content=content,
            finish_reason=finish_reason,
            usage=_openai_usage(body.get("usage")),
            raw=raw,
        )
