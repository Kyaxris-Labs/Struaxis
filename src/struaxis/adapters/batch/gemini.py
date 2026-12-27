"""Google Gemini Batch API provider using inline ``batchGenerateContent`` requests.

Endpoint flow (base URL ``https://generativelanguage.googleapis.com/v1beta``):

* submit: ``POST /v1beta/models/{model}:batchGenerateContent`` with
  ``{"batch": {"display_name": ..., "input_config": {"requests": {"requests": [...]}}}}``;
  each inline request carries ``{"request": <GenerateContentRequest>,
  "metadata": {"key": <custom_id>}}``;
* get: ``GET /v1beta/{name}`` where ``name`` is ``batches/{batch_id}``;
* cancel: ``POST /v1beta/{name}:cancel`` (falls back to ``get`` when the service
  returns an empty object); ``delete(name)`` calls ``DELETE /v1beta/{name}``;
* results: read inline responses from a completed operation's
  ``response.inlinedResponses`` (or snake_case ``inlined_responses``) and parse
  candidates, usage metadata, prompt feedback and per-request errors.

Only inline batch submission is implemented. File-based batches (large JSONL
uploads) are out of scope: if an operation completes with ``responsesFile`` /
``fileName`` instead of inline responses, :meth:`results` raises :class:`BatchError`
explaining that file-based results are unsupported. Gemini supports cancel and
delete via the documented endpoints above.

Reference: https://ai.google.dev/gemini-api/docs/batch-mode and
https://ai.google.dev/api/batch-api (retrieved 2026-12-27).
"""

from __future__ import annotations

import copy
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
    _coerce_count,
    _format_error_value,
    normalize_status,
)

_MISSING = object()


def _gemini_text(parts: Any) -> str:
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for part in parts:
        if (
            isinstance(part, Mapping)
            and isinstance(part.get("text"), str)
            and not part.get("thought")
        ):
            texts.append(part["text"])
    return "".join(texts)


def _pick(mapping: Mapping[str, Any], camel: str, snake: str) -> Any:
    if camel in mapping:
        return mapping[camel]
    return mapping.get(snake)


def _gemini_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt = _coerce_count(_pick(raw, "promptTokenCount", "prompt_token_count"))
    completion = _coerce_count(_pick(raw, "candidatesTokenCount", "candidates_token_count"))
    total_raw = _pick(raw, "totalTokenCount", "total_token_count")
    total = _coerce_count(total_raw) if total_raw is not None else prompt + completion
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def _user_parts(content: Any, *, index: int) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, str):
                parts.append({"text": block})
            elif isinstance(block, Mapping):
                block_type = block.get("type")
                if block_type in (None, "text"):
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise BatchValidationError(
                            f"messages[{index}] text content blocks must have a string 'text'"
                        )
                    parts.append({"text": text})
                else:
                    raise BatchValidationError(
                        f"messages[{index}] has unsupported content block type "
                        f"{block_type!r} for Gemini"
                    )
            else:
                raise BatchValidationError(
                    f"messages[{index}] content blocks must be strings or mappings"
                )
        return parts
    raise BatchValidationError(
        f"messages[{index}] content must be a string or list of content blocks"
    )


def _system_parts(content: Any, *, index: int) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, str):
                parts.append({"text": block})
            elif isinstance(block, Mapping):
                block_type = block.get("type")
                text = block.get("text")
                if (
                    block_type in (None, "text")
                    and isinstance(text, str)
                    and set(block.keys()) <= {"type", "text"}
                ):
                    parts.append({"text": text})
                else:
                    raise BatchValidationError(
                        f"messages[{index}] system messages only support text content "
                        "for Gemini"
                    )
            else:
                raise BatchValidationError(
                    f"messages[{index}] system content blocks must be strings or mappings"
                )
        return parts
    raise BatchValidationError(
        f"messages[{index}] system content must be a string or list of text blocks"
    )


def _merge_system_instruction(body: dict[str, Any], system_parts: list[dict[str, Any]]) -> None:
    if not system_parts:
        return
    existing = body.pop("systemInstruction", None)
    snake_existing = body.pop("system_instruction", None)
    if existing is None:
        existing = snake_existing
    existing_parts: list[Any] = []
    if existing is not None:
        if isinstance(existing, str):
            existing_parts = [{"text": existing}]
        elif isinstance(existing, Mapping):
            raw_parts = existing.get("parts")
            if not isinstance(raw_parts, list):
                raise BatchValidationError(
                    "system_instruction must contain a 'parts' list"
                )
            existing_parts = copy.deepcopy(raw_parts)
        elif isinstance(existing, list):
            existing_parts = copy.deepcopy(existing)
        else:
            raise BatchValidationError(
                "system_instruction must be a string, list or mapping with 'parts'"
            )
    body["system_instruction"] = {"parts": existing_parts + system_parts}


def _model_path_name(model: str) -> str:
    name = model.strip()
    if name.startswith("models/"):
        name = name[len("models/") :]
    return name


def _optional_id(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _extract_file_id(raw: Mapping[str, Any]) -> str | None:
    for container_key in ("response", "output", "dest"):
        container = raw.get(container_key)
        if not isinstance(container, Mapping):
            continue
        for key in ("responsesFile", "responses_file", "fileName", "file_name"):
            candidate = _optional_id(container.get(key))
            if candidate is not None:
                return candidate
    return None


class GeminiBatchProvider(BatchProvider):
    """Gemini Batch API client using inline ``batchGenerateContent`` requests.

    Every request resolves its model from ``params["model"]`` or the configured
    ``model``; all requests in one batch must use the same model because the
    model is part of the ``batchGenerateContent`` endpoint path. Provider-neutral
    messages are converted to ``contents`` (``assistant`` -> ``model``), system
    messages become ``system_instruction``, and remaining ``params`` are passed
    through as ``GenerateContentRequest`` fields.
    """

    provider_name = "gemini"
    default_max_requests = 50_000

    def __init__(
        self,
        *,
        api_key_env: str = "GEMINI_API_KEY",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        model: str | None = None,
        display_name: str = "struaxis-batch",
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
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise BatchConfigError("model must be a non-empty string or None")
        if not isinstance(display_name, str) or not display_name.strip():
            raise BatchConfigError("display_name must be a non-empty string")
        if default_params is not None and not isinstance(default_params, Mapping):
            raise BatchConfigError("default_params must be a mapping")
        try:
            copied_params = copy.deepcopy(dict(default_params or {}))
        except Exception:
            raise BatchConfigError("default_params must be copyable") from None
        self.model = model.strip() if isinstance(model, str) else None
        self.display_name = display_name.strip()
        self.default_params: dict[str, Any] = copied_params

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(provider={self.provider_name!r}, "
            f"api_key_env={self.api_key_env!r}, base_url={self.base_url!r}, "
            f"model={self.model!r}, display_name={self.display_name!r}, "
            f"timeout={self.timeout!r})"
        )

    def _auth_headers(self, api_key: str) -> dict[str, str]:
        return {"x-goog-api-key": api_key}

    def _batch_name(self, batch_id: str) -> str:
        batch_id = self._validate_batch_id(batch_id)
        if batch_id.startswith("batches/"):
            return batch_id
        return f"batches/{batch_id}"

    def _build_inline(
        self, requests: Sequence[BatchRequest]
    ) -> tuple[str, list[dict[str, Any]]]:
        entries: list[dict[str, Any]] = []
        resolved_model: str | None = None
        for request in requests:
            params = copy.deepcopy(dict(self.default_params))
            params.update(copy.deepcopy(dict(request.params)))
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
                model = raw_model.strip()
            if resolved_model is None:
                resolved_model = model
            elif model != resolved_model:
                raise BatchValidationError(
                    "all requests in a Gemini batch must use the same model"
                )

            params.pop("messages", None)
            params.pop("contents", None)
            contents: list[dict[str, Any]] = []
            system_parts: list[dict[str, Any]] = []
            for index, message in enumerate(request.messages):
                role = message.get("role")
                content = message.get("content")
                if role == "system":
                    system_parts.extend(_system_parts(content, index=index))
                elif role == "user":
                    contents.append({"role": "user", "parts": _user_parts(content, index=index)})
                elif role == "assistant":
                    contents.append({"role": "model", "parts": _user_parts(content, index=index)})
                else:
                    raise BatchValidationError(
                        f"messages[{index}] has unsupported role {role!r} for Gemini messages"
                    )
            if not contents:
                raise BatchValidationError(
                    "Gemini batch request must contain at least one user or assistant message"
                )
            body = dict(params)
            _merge_system_instruction(body, system_parts)
            body["contents"] = contents
            entries.append(
                {
                    "request": body,
                    "metadata": {"key": request.custom_id},
                }
            )
        if resolved_model is None:  # pragma: no cover - non-empty requests guaranteed
            raise BatchValidationError("requests must not be empty")
        return resolved_model, entries

    def submit(  # type: ignore[override]
        self,
        requests: Iterable[BatchRequest],
        *,
        display_name: str | None = None,
        priority: int | None = None,
        estimated_cost_usd: float | None = None,
    ) -> BatchJob:
        items = self._validate_requests(requests)
        model, entries = self._build_inline(items)
        display = self.display_name if display_name is None else display_name
        if not isinstance(display, str) or not display.strip():
            raise BatchValidationError("display_name must be a non-empty string")
        batch: dict[str, Any] = {
            "display_name": display.strip(),
            "input_config": {"requests": {"requests": entries}},
        }
        if priority is not None:
            if isinstance(priority, bool) or not isinstance(priority, int):
                raise BatchValidationError("priority must be an integer or None")
            batch["priority"] = priority
        payload = {"batch": batch}
        self._ensure_json_serializable(payload, context="Gemini batch payload")
        self._preflight_budget(
            requests=len(items), estimated_cost_usd=estimated_cost_usd
        )

        api_key = self._read_api_key()
        secrets = (api_key,)
        model_name = _model_path_name(model)
        response = self._request(
            "POST",
            f"models/{quote(model_name, safe='')}:batchGenerateContent",
            headers=self._auth_headers(api_key),
            json_body=payload,
            secrets=secrets,
            context="batch create",
        )
        data = self._json_object(response, context="batch create", secrets=secrets)
        job = self._parse_job(data, secrets=secrets)
        self._note_submitted(
            job,
            custom_ids=[item.custom_id for item in items],
            model=model,
            request_count=len(items),
        )
        return job

    def get(self, batch_id: str | None = None) -> BatchJob:
        if batch_id is None:
            batch_id = self._attached_batch_id
        name = self._batch_name(self._validate_batch_id(batch_id))
        api_key = self._read_api_key()
        secrets = (api_key,)
        response = self._request(
            "GET",
            quote(name, safe="/"),
            headers=self._auth_headers(api_key),
            secrets=secrets,
            context="batch retrieve",
        )
        data = self._json_object(response, context="batch retrieve", secrets=secrets)
        job = self._parse_job(data, secrets=secrets)
        self._note_job(job)
        return job

    def cancel(self, batch_id: str | None = None) -> BatchJob:
        if batch_id is None:
            batch_id = self._attached_batch_id
        name = self._batch_name(self._validate_batch_id(batch_id))
        api_key = self._read_api_key()
        secrets = (api_key,)
        response = self._request(
            "POST",
            f"{quote(name, safe='/')}:cancel",
            headers=self._auth_headers(api_key),
            secrets=secrets,
            context="batch cancel",
        )
        data = self._json_object(response, context="batch cancel", secrets=secrets)
        if _optional_id(data.get("name")) is not None:
            job = self._parse_job(data, secrets=secrets)
        else:
            # Some responses return an empty object; fetch the authoritative state.
            job = self.get(name)
        self._note_job(job)
        return job

    def delete(self, batch_id: str | None = None) -> None:
        """Delete a batch operation (Gemini ``DELETE /v1beta/batches/{id}``)."""

        if batch_id is None:
            batch_id = self._attached_batch_id
        name = self._batch_name(self._validate_batch_id(batch_id))
        api_key = self._read_api_key()
        self._request(
            "DELETE",
            quote(name, safe="/"),
            headers=self._auth_headers(api_key),
            secrets=(api_key,),
            context="batch delete",
        )

    def results(self, batch_id: str | None = None) -> list[BatchResult]:
        if batch_id is None:
            batch_id = self._attached_batch_id
        name = self._batch_name(self._validate_batch_id(batch_id))
        job = self.get(name)
        self._require_completed(job)
        secrets = self._optional_secrets()

        raw = job.raw
        output: Mapping[str, Any] | None = None
        for key in ("response", "output", "dest"):
            candidate = raw.get(key)
            if isinstance(candidate, Mapping):
                output = candidate
                break
        if output is None:
            output = raw

        inline = output.get("inlinedResponses")
        if inline is None:
            inline = output.get("inlined_responses")
        if inline is None:
            file_id = _extract_file_id(raw) or job.output_file_id
            if file_id:
                raise BatchError(
                    "Gemini file-based batch results are not supported by "
                    "GeminiBatchProvider; only inline batch requests are supported"
                )
            raise BatchError(
                f"Gemini batch {job.batch_id!r} completed without inlinedResponses"
            )
        if not isinstance(inline, list):
            raise BatchError(
                f"Gemini batch {job.batch_id!r} has a malformed inlinedResponses field"
            )

        results: list[BatchResult] = []
        for index, entry in enumerate(inline):
            if not isinstance(entry, Mapping):
                raise BatchError(f"Gemini batch result at index {index} must be an object")
            entry_raw = dict(entry)
            metadata = entry.get("metadata")
            custom_id = metadata.get("key") if isinstance(metadata, Mapping) else None
            if not isinstance(custom_id, str) or not custom_id.strip():
                raise BatchError(
                    f"Gemini batch result at index {index} is missing metadata.key"
                )
            custom_id = custom_id.strip()
            if entry.get("error") is not None:
                error_text = _format_error_value(
                    entry.get("error"), secrets, fallback="request failed"
                )
                results.append(BatchResult(custom_id=custom_id, error=error_text, raw=entry_raw))
                continue
            response_obj = entry.get("response")
            if not isinstance(response_obj, Mapping):
                raise BatchError(
                    f"Gemini batch result for {custom_id!r} is missing a 'response' object"
                )
            results.append(self._parse_response(custom_id, response_obj, entry_raw))
        self._record_results_usage(job, results)
        return results

    @staticmethod
    def _parse_response(
        custom_id: str, response_obj: Mapping[str, Any], entry_raw: dict[str, Any]
    ) -> BatchResult:
        candidates = response_obj.get("candidates")
        if isinstance(candidates, list) and candidates:
            candidate = candidates[0]
            if not isinstance(candidate, Mapping):
                raise BatchError(
                    f"Gemini batch result for {custom_id!r} has a malformed first candidate"
                )
            content_obj = candidate.get("content")
            parts = content_obj.get("parts") if isinstance(content_obj, Mapping) else None
            content = _gemini_text(parts)
            raw_finish = _pick(candidate, "finishReason", "finish_reason")
            finish_reason = raw_finish if isinstance(raw_finish, str) else None
            usage_raw = _pick(response_obj, "usageMetadata", "usage_metadata")
            return BatchResult(
                custom_id=custom_id,
                content=content,
                finish_reason=finish_reason,
                usage=_gemini_usage(usage_raw),
                raw=entry_raw,
            )
        prompt_feedback = _pick(response_obj, "promptFeedback", "prompt_feedback")
        if isinstance(prompt_feedback, Mapping) and prompt_feedback.get("blockReason") is not None:
            reason = prompt_feedback.get("blockReason")
            return BatchResult(
                custom_id=custom_id, error=f"prompt blocked: {reason}", raw=entry_raw
            )
        raise BatchError(f"Gemini batch result for {custom_id!r} has no candidates")

    def _parse_job(self, payload: Mapping[str, Any], *, secrets: Sequence[str]) -> BatchJob:
        raw = dict(payload)
        batch_id = raw.get("name")
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise BatchError("gemini batch operation is missing a valid 'name'")
        batch_id = batch_id.strip()
        raw_metadata = raw.get("metadata")
        metadata: Mapping[str, Any] = raw_metadata if isinstance(raw_metadata, Mapping) else {}
        raw_state = metadata.get("state") if metadata.get("state") is not None else raw.get("state")
        raw_status = (
            raw_state.strip()
            if isinstance(raw_state, str) and raw_state.strip()
            else None
        )
        error_obj = raw.get("error")
        error = _format_error_value(error_obj, secrets) if error_obj is not None else None
        if raw_status is not None:
            status = normalize_status(raw_status, "gemini")
        elif raw.get("done") is True:
            if isinstance(error_obj, Mapping) and error_obj.get("code") == 1:
                status = "canceled"
            elif error_obj is not None:
                status = "failed"
            else:
                status = "completed"
        else:
            status = "in_progress"

        counts: dict[str, int] = {}
        raw_stats = metadata.get("batchStats")
        if not isinstance(raw_stats, Mapping):
            raw_stats = metadata.get("batch_stats")
        if not isinstance(raw_stats, Mapping):
            raw_stats = raw.get("batchStats")
        if not isinstance(raw_stats, Mapping):
            raw_stats = raw.get("batch_stats")
        stats: Mapping[str, Any] = raw_stats if isinstance(raw_stats, Mapping) else {}
        if isinstance(stats, Mapping):
            counts = {
                "total": _coerce_count(_pick(stats, "requestCount", "request_count")),
                "completed": _coerce_count(
                    _pick(stats, "successfulRequestCount", "successful_request_count")
                ),
                "failed": _coerce_count(
                    _pick(stats, "failedRequestCount", "failed_request_count")
                ),
                "processing": _coerce_count(
                    _pick(stats, "pendingRequestCount", "pending_request_count")
                ),
            }

        return BatchJob(
            batch_id=batch_id,
            status=status,
            provider=self.provider_name,
            request_counts=counts,
            output_file_id=_extract_file_id(raw),
            error_file_id=None,
            canceled_at=None,
            expires_at=None,
            raw_status=raw_status,
            error=error,
            raw=raw,
        )
