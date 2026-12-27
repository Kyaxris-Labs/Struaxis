"""Async Anthropic Messages API teacher adapter."""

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

ANTHROPIC_API_VERSION = "2026-10-21"
DEFAULT_MAX_TOKENS = 1024


def _system_text(content: Any, *, index: int) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        texts: list[str] = []
        for block_index, block in enumerate(content):
            if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                texts.append(block["text"])
            else:
                raise _TeacherRequestError(
                    f"messages[{index}].content[{block_index}] must be a text block for Anthropic"
                )
        if not texts:
            raise _TeacherRequestError(
                f"messages[{index}].content must be a non-empty text block list for Anthropic"
            )
        return "\n".join(texts)
    raise _TeacherRequestError(
        f"messages[{index}] system content must be a string or text blocks for Anthropic"
    )


class AnthropicTeacher(_BaseTeacher):
    """Async client for the Anthropic Messages API.

    The API key is read at request time from ``config.api_key_env`` and sent
    only in the ``x-api-key`` header. The stable ``anthropic-version`` header
    defaults to ``2026-10-21``. System messages are lifted into the top-level
    ``system`` field; user/assistant messages stay in ``messages``. A
    ``max_tokens`` parameter is required by Anthropic, so ``1024`` is added
    unless configured through ``default_params`` or per-request params.
    """

    @classmethod
    def _normalize_config(cls, config: TeacherConfig) -> TeacherConfig:
        return _provider_config(
            config,
            default_base_url="https://api.anthropic.com/v1",
            default_api_key_env="ANTHROPIC_API_KEY",
            default_provider="anthropic",
        )

    def _build_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/messages"

    def _build_headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        merged_params: dict[str, Any],
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        dialogue: list[dict[str, Any]] = []
        for index, message in enumerate(messages):
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                system_parts.append(_system_text(content, index=index))
            elif role in ("user", "assistant"):
                dialogue.append({"role": role, "content": content})
            else:
                raise _TeacherRequestError(
                    f"messages[{index}] has unsupported role {role!r} for Anthropic; "
                    "use 'system', 'user' or 'assistant'"
                )
        if not dialogue:
            raise _TeacherRequestError(
                "messages must include at least one user or assistant message for Anthropic"
            )

        payload: dict[str, Any] = dict(merged_params)
        if payload.get("max_tokens") is None:
            payload["max_tokens"] = DEFAULT_MAX_TOKENS
        payload["model"] = self.config.model
        payload["messages"] = dialogue
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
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
                f"Malformed Anthropic teacher response for request {request_hash_value}: "
                "response JSON must be an object"
            )
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise TeacherResponseError(
                f"Malformed Anthropic teacher response for request {request_hash_value}: "
                "response must include a 'content' list"
            )
        texts: list[str] = []
        found_text = False
        for block in blocks:
            if not isinstance(block, Mapping):
                raise TeacherResponseError(
                    f"Malformed Anthropic teacher response for request {request_hash_value}: "
                    "content blocks must be objects"
                )
            if block.get("type") != "text":
                continue
            raw_text = block.get("text")
            if not isinstance(raw_text, str):
                raise TeacherResponseError(
                    f"Malformed Anthropic teacher response for request {request_hash_value}: "
                    "text block 'text' must be a string"
                )
            found_text = True
            texts.append(raw_text)
        if not found_text:
            raise TeacherResponseError(
                f"Malformed Anthropic teacher response for request {request_hash_value}: "
                "response must include at least one text block"
            )

        raw_model = data.get("model")
        model = raw_model if isinstance(raw_model, str) and raw_model else self.config.model
        raw_usage = data.get("usage")
        if not isinstance(raw_usage, Mapping):
            raw_usage = {}
        prompt_tokens = _token_int(raw_usage.get("input_tokens", 0))
        completion_tokens = _token_int(raw_usage.get("output_tokens", 0))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        usage.update(_prompt_cache_usage(raw_usage))
        raw_stop = data.get("stop_reason")
        finish_reason = raw_stop if isinstance(raw_stop, str) else None
        return "".join(texts), model, usage, finish_reason


__all__ = ["AnthropicTeacher"]
