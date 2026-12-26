"""Dependency-free JSON-schema subset validation and admission gate."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from struaxis.adapters.gates.base import GateResult, result

_TYPE_CHECKS = ("object", "array", "string", "number", "integer", "boolean", "null")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, (list, tuple))
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return _is_number(value)
    if expected == "integer":
        return _is_integer(value)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def _json_equal(left: Any, right: Any) -> bool:
    """JSON-style equality where booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if _is_number(left) and _is_number(right):
        return left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if len(left) != len(right):
            return False
        return all(
            key in right and _json_equal(item, right[key])
            for key, item in left.items()
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(_json_equal(a, b) for a, b in zip(left, right, strict=True))
    if type(left) is not type(right):
        return False
    return bool(left == right)


def _child_path(path: str, key: Any) -> str:
    return f"{path}.{key}"


def _validate(value: Any, schema: Mapping[str, Any], path: str, errors: list[str]) -> None:
    if not isinstance(schema, Mapping):
        errors.append(f"{path}: invalid subschema (expected object)")
        return

    if "type" in schema:
        raw_type = schema["type"]
        if isinstance(raw_type, str):
            types: list[Any] = [raw_type]
        elif isinstance(raw_type, (list, tuple)):
            types = list(raw_type)
        else:
            types = []
        if not types or not all(isinstance(item, str) for item in types):
            errors.append(f"{path}: invalid schema type {raw_type!r}")
        else:
            for item in types:
                if item not in _TYPE_CHECKS:
                    errors.append(f"{path}: unknown schema type {item!r}")
            known = [item for item in types if item in _TYPE_CHECKS]
            if known and not any(_matches_type(value, item) for item in known):
                expected = " or ".join(known)
                errors.append(f"{path}: expected {expected}, got {_type_name(value)}")

    if "enum" in schema:
        allowed_values = schema["enum"]
        if not isinstance(allowed_values, (list, tuple)):
            errors.append(f"{path}: invalid schema enum (expected array)")
        elif not any(_json_equal(value, item) for item in allowed_values):
            errors.append(f"{path}: value {value!r} is not one of {list(allowed_values)!r}")

    if "const" in schema:
        expected_const = schema["const"]
        if not _json_equal(value, expected_const):
            errors.append(f"{path}: value {value!r} does not equal const {expected_const!r}")

    if isinstance(value, Mapping):
        if "required" in schema:
            required = schema["required"]
            if not isinstance(required, (list, tuple)):
                errors.append(f"{path}: invalid schema required (expected array)")
            else:
                for key in required:
                    if key not in value:
                        errors.append(f"{path}: missing required property {key!r}")

        properties = schema.get("properties")
        props: Mapping[str, Any] = {}
        if properties is not None:
            if isinstance(properties, Mapping):
                props = properties
                for key, subschema in props.items():
                    if key in value:
                        _validate(value[key], subschema, _child_path(path, key), errors)
            else:
                errors.append(f"{path}: invalid schema properties (expected object)")

        if "additionalProperties" in schema:
            additional = schema["additionalProperties"]
            extras = [key for key in value if key not in props]
            if additional is False:
                for key in extras:
                    errors.append(f"{_child_path(path, key)}: additional property not allowed")
            elif isinstance(additional, Mapping):
                for key in extras:
                    _validate(value[key], additional, _child_path(path, key), errors)
            elif additional is not True:
                errors.append(
                    f"{path}: invalid schema additionalProperties (expected boolean or object)"
                )

        if "minProperties" in schema:
            limit = schema["minProperties"]
            if not _is_integer(limit):
                errors.append(f"{path}: invalid schema minProperties {limit!r}")
            elif len(value) < limit:
                errors.append(
                    f"{path}: object has {len(value)} properties, fewer than minProperties {limit}"
                )

        if "maxProperties" in schema:
            limit = schema["maxProperties"]
            if not _is_integer(limit):
                errors.append(f"{path}: invalid schema maxProperties {limit!r}")
            elif len(value) > limit:
                errors.append(
                    f"{path}: object has {len(value)} properties, more than maxProperties {limit}"
                )

    if isinstance(value, (list, tuple)):
        if "items" in schema:
            items = schema["items"]
            if isinstance(items, Mapping):
                for index, item in enumerate(value):
                    _validate(item, items, f"{path}[{index}]", errors)
            else:
                errors.append(f"{path}: invalid schema items (expected object)")

        if "minItems" in schema:
            limit = schema["minItems"]
            if not _is_integer(limit):
                errors.append(f"{path}: invalid schema minItems {limit!r}")
            elif len(value) < limit:
                errors.append(
                    f"{path}: array has {len(value)} items, fewer than minItems {limit}"
                )

        if "maxItems" in schema:
            limit = schema["maxItems"]
            if not _is_integer(limit):
                errors.append(f"{path}: invalid schema maxItems {limit!r}")
            elif len(value) > limit:
                errors.append(
                    f"{path}: array has {len(value)} items, more than maxItems {limit}"
                )

        if "uniqueItems" in schema:
            unique_items = schema["uniqueItems"]
            if not isinstance(unique_items, bool):
                errors.append(f"{path}: invalid schema uniqueItems (expected boolean)")
            elif unique_items:
                for index, item in enumerate(value):
                    for previous_index in range(index):
                        if _json_equal(item, value[previous_index]):
                            errors.append(
                                f"{path}[{index}]: duplicate item "
                                f"(uniqueItems; first seen at index {previous_index})"
                            )
                            break

    if isinstance(value, str):
        if "minLength" in schema:
            limit = schema["minLength"]
            if not _is_integer(limit):
                errors.append(f"{path}: invalid schema minLength {limit!r}")
            elif len(value) < limit:
                errors.append(
                    f"{path}: string length {len(value)} is less than minLength {limit}"
                )

        if "maxLength" in schema:
            limit = schema["maxLength"]
            if not _is_integer(limit):
                errors.append(f"{path}: invalid schema maxLength {limit!r}")
            elif len(value) > limit:
                errors.append(
                    f"{path}: string length {len(value)} is more than maxLength {limit}"
                )

        if "pattern" in schema:
            pattern = schema["pattern"]
            if not isinstance(pattern, str):
                errors.append(f"{path}: invalid schema pattern {pattern!r}")
            else:
                try:
                    matched = re.search(pattern, value) is not None
                except re.error as exc:
                    errors.append(f"{path}: invalid schema pattern {pattern!r}: {exc}")
                else:
                    if not matched:
                        errors.append(f"{path}: string does not match pattern {pattern!r}")

    if _is_number(value):
        if "minimum" in schema:
            limit = schema["minimum"]
            if not _is_number(limit):
                errors.append(f"{path}: invalid schema minimum {limit!r}")
            elif value < limit:
                errors.append(f"{path}: value {value!r} is less than minimum {limit!r}")

        if "maximum" in schema:
            limit = schema["maximum"]
            if not _is_number(limit):
                errors.append(f"{path}: invalid schema maximum {limit!r}")
            elif value > limit:
                errors.append(f"{path}: value {value!r} is greater than maximum {limit!r}")

        if "exclusiveMinimum" in schema:
            limit = schema["exclusiveMinimum"]
            if not _is_number(limit):
                errors.append(f"{path}: invalid schema exclusiveMinimum {limit!r}")
            elif value <= limit:
                errors.append(
                    f"{path}: value {value!r} is not greater than exclusiveMinimum {limit!r}"
                )

        if "exclusiveMaximum" in schema:
            limit = schema["exclusiveMaximum"]
            if not _is_number(limit):
                errors.append(f"{path}: invalid schema exclusiveMaximum {limit!r}")
            elif value >= limit:
                errors.append(
                    f"{path}: value {value!r} is not less than exclusiveMaximum {limit!r}"
                )


def validate_schema(value: Any, schema: Mapping[str, Any]) -> list[str]:
    """Validate ``value`` against a dependency-free JSON-schema subset.

    Returns a list of human-readable errors prefixed with a JSON-path-like
    location (root ``$``, object children ``$.key``, array items ``$[0]``).
    An empty list means the value is valid.
    """
    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping")
    errors: list[str] = []
    _validate(value, schema, "$", errors)
    return errors


class SchemaGate:
    """Admission gate that validates a value against a JSON-schema subset."""

    def __init__(self, schema: Mapping[str, Any], name: str = "schema") -> None:
        if not isinstance(schema, Mapping):
            raise TypeError("schema must be a mapping")
        self.schema = schema
        self.name = name

    def check(self, value: Any) -> GateResult:
        errors = validate_schema(value, self.schema)
        return result(self.name, errors, {"checked": 1, "errors": len(errors)})

    def __call__(self, value: Any) -> GateResult:
        return self.check(value)

    def require(self, value: Any) -> GateResult:
        return self.check(value).require()
