"""Async Google Gemini generateContent API teacher adapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from struaxis.adapters.teacher.openai_compatible import (
    TeacherConfig,
    TeacherResponseError,
    _BaseTeacher,
    _decode_response_json,
    _prompt_cache_usage,
    _provider_config,
    _TeacherRequestError,
    _token_int,
)
from struaxis.redaction import redact_text

_GENERATION_CONFIG_ALIASES: dict[str, str] = {
    "temperature": "temperature",
    "top_p": "topP",
    "topP": "topP",
    "top_k": "topK",
    "topK": "topK",
    "max_tokens": "maxOutputTokens",
    "max_output_tokens": "maxOutputTokens",
    "max_completion_tokens": "maxOutputTokens",
    "maxOutputTokens": "maxOutputTokens",
    "stop": "stopSequences",
    "stop_sequences": "stopSequences",
    "stopSequences": "stopSequences",
    "n": "candidateCount",
    "candidate_count": "candidateCount",
    "candidateCount": "candidateCount",
    "seed": "seed",
    "presence_penalty": "presencePenalty",
    "presencePenalty": "presencePenalty",
    "frequency_penalty": "frequencyPenalty",
    "frequencyPenalty": "frequencyPenalty",
    "response_mime_type": "responseMimeType",
    "responseMimeType": "responseMimeType",
    "response_schema": "responseSchema",
    "responseSchema": "responseSchema",
    "response_json_schema": "responseJsonSchema",
    "responseJsonSchema": "responseJsonSchema",
    "thinking_config": "thinkingConfig",
    "thinkingConfig": "thinkingConfig",
}

_TOP_LEVEL_ALIASES: dict[str, str] = {
    "safety_settings": "safetySettings",
    "safetySettings": "safetySettings",
    "tools": "tools",
    "tool_config": "toolConfig",
    "toolConfig": "toolConfig",
    "cached_content": "cachedContent",
    "cachedContent": "cachedContent",
    "labels": "labels",
}


def _gemini_parts(content: Any, *, index: int) -> list[dict[str, str]]:
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, (list, tuple)):
        parts: list[dict[str, str]] = []
        for item_index, item in enumerate(content):
            if isinstance(item, str):
                parts.append({"text": item})
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append({"text": item["text"]})
            else:
                raise _TeacherRequestError(
                    f"messages[{index}].content[{item_index}] must be text for Gemini"
                )
        if not parts:
            raise _TeacherRequestError(
                f"messages[{index}].content must be a non-empty text list for Gemini"
            )
        return parts
    raise _TeacherRequestError(
        f"messages[{index}].content must be a string or text parts list for Gemini"
    )


def _gemini_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        raw = {}
    prompt_tokens = _token_int(raw.get("promptTokenCount", 0))
    completion_tokens = _token_int(raw.get("candidatesTokenCount", 0))
    if "totalTokenCount" in raw:
        total_tokens = _token_int(raw.get("totalTokenCount"))
    else:
        total_tokens = prompt_tokens + completion_tokens
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    usage.update(_prompt_cache_usage(raw))
    return usage


def _block_reason(data: Mapping[str, Any]) -> str | None:
    prompt_feedback = data.get("promptFeedback")
    if isinstance(prompt_feedback, Mapping):
        raw_reason = prompt_feedback.get("blockReason")
        if isinstance(raw_reason, str) and raw_reason.strip():
            return raw_reason
        if raw_reason is not None and not isinstance(raw_reason, bool):
            text = str(raw_reason).strip()
            if text:
                return text
    raw_reason = data.get("blockReason")
    if isinstance(raw_reason, str) and raw_reason.strip():
        return raw_reason
    if raw_reason is not None and not isinstance(raw_reason, bool):
        text = str(raw_reason).strip()
        if text:
            return text
    return None


class GeminiTeacher(_BaseTeacher):
    """Async client for the Gemini ``generateContent`` REST endpoint.

    The API key is read at request time from ``config.api_key_env`` and sent
    only in the ``x-goog-api-key`` header (never as a query parameter). System
    messages map to ``systemInstruction``, assistant messages map to the Gemini
    ``model`` role, and common sampling params are normalized into
    ``generationConfig``. Blocked or empty candidates raise
    :class:`TeacherResponseError` with redacted details.
    """

    @classmethod
    def _normalize_config(cls, config: TeacherConfig) -> TeacherConfig:
        return _provider_config(
            config,
            default_base_url="https://generativelanguage.googleapis.com/v1beta",
            default_api_key_env="GEMINI_API_KEY",
            default_provider="gemini",
        )

    def _build_url(self) -> str:
        model = self.config.model.strip()
        if model.startswith("models/"):
            model = model[len("models/") :]
        return f"{self.config.base_url.rstrip('/')}/models/{model}:generateContent"

    def _build_headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        merged_params: dict[str, Any],
    ) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        system_texts: list[str] = []
        for index, message in enumerate(messages):
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                parts = _gemini_parts(content, index=index)
                system_texts.append("".join(part["text"] for part in parts))
            elif role == "user":
                contents.append({"role": "user", "parts": _gemini_parts(content, index=index)})
            elif role in ("assistant", "model"):
                contents.append({"role": "model", "parts": _gemini_parts(content, index=index)})
            else:
                raise _TeacherRequestError(
                    f"messages[{index}] has unsupported role {role!r} for Gemini; "
                    "use 'system', 'user' or 'assistant'"
                )
        if not contents:
            raise _TeacherRequestError(
                "messages must include at least one user or assistant message for Gemini"
            )

        payload: dict[str, Any] = {"contents": contents}
        if system_texts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_texts)}]
            }
        generation_config: dict[str, Any] = {}
        top_level: dict[str, Any] = {}
        for key, value in merged_params.items():
            if key in _TOP_LEVEL_ALIASES:
                top_level[_TOP_LEVEL_ALIASES[key]] = value
            elif key in _GENERATION_CONFIG_ALIASES:
                generation_config[_GENERATION_CONFIG_ALIASES[key]] = value
            else:
                generation_config[key] = value
        if generation_config:
            payload["generationConfig"] = generation_config
        payload.update(top_level)
        return payload

    def _parse_success_response(
        self,
        response: Any,
        *,
        request_hash_value: str,
        secrets: Sequence[str],
    ) -> tuple[str, str, dict[str, int], str | None]:
        data = _decode_response_json(
            response,
            request_hash_value=request_hash_value,
            secrets=secrets,
        )
        if not isinstance(data, Mapping):
            raise TeacherResponseError(
                f"Malformed Gemini teacher response for request {request_hash_value}: "
                "response JSON must be an object"
            )
        blocked = _block_reason(data)
        if blocked is not None:
            message = redact_text(
                f"Gemini teacher response was blocked for request {request_hash_value}: {blocked}",
                secrets,
            )
            raise TeacherResponseError(message)

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise TeacherResponseError(
                f"Malformed Gemini teacher response for request {request_hash_value}: "
                "response must include a non-empty 'candidates' list"
            )
        candidate = candidates[0]
        if not isinstance(candidate, Mapping):
            raise TeacherResponseError(
                f"Malformed Gemini teacher response for request {request_hash_value}: "
                "first candidate must be an object"
            )
        raw_finish = candidate.get("finishReason")
        finish_reason = raw_finish if isinstance(raw_finish, str) else None
        content_obj = candidate.get("content")
        if not isinstance(content_obj, Mapping):
            raise TeacherResponseError(
                f"Malformed Gemini teacher response for request {request_hash_value}: "
                "first candidate must include a 'content' object"
            )
        parts = content_obj.get("parts")
        if not isinstance(parts, list) or not parts:
            suffix = f" (finishReason={finish_reason})" if finish_reason else ""
            raise TeacherResponseError(
                f"Malformed Gemini teacher response for request {request_hash_value}: "
                f"candidate content must include a non-empty 'parts' list{suffix}"
            )
        texts: list[str] = []
        for part in parts:
            if not isinstance(part, Mapping):
                raise TeacherResponseError(
                    f"Malformed Gemini teacher response for request {request_hash_value}: "
                    "candidate parts must be objects"
                )
            if "text" not in part:
                continue
            raw_text = part.get("text")
            if not isinstance(raw_text, str):
                raise TeacherResponseError(
                    f"Malformed Gemini teacher response for request {request_hash_value}: "
                    "candidate part 'text' must be a string"
                )
            texts.append(raw_text)
        if not texts:
            suffix = f" (finishReason={finish_reason})" if finish_reason else ""
            raise TeacherResponseError(
                f"Malformed Gemini teacher response for request {request_hash_value}: "
                f"candidate content must include at least one text part{suffix}"
            )
        content = "".join(texts)
        if content == "":
            suffix = f" (finishReason={finish_reason})" if finish_reason else ""
            raise TeacherResponseError(
                f"Malformed Gemini teacher response for request {request_hash_value}: "
                f"candidate returned empty text{suffix}"
            )

        model: str | None = None
        for key in ("modelVersion", "model"):
            raw_model = data.get(key)
            if isinstance(raw_model, str) and raw_model:
                model = raw_model
                break
        if model is None:
            model = self.config.model
        usage = _gemini_usage(data.get("usageMetadata"))
        return content, model, usage, finish_reason


__all__ = ["GeminiTeacher"]
