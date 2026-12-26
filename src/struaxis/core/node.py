"""Node declarations, retry policies and source fingerprinting."""

from __future__ import annotations

import hashlib
import inspect
import math
import textwrap
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from struaxis.core.types import TypeMarker


@dataclass(frozen=True)
class RetryPolicy:
    """Retry/backoff settings for a node.

    All values must be non-negative and finite. ``max_retries`` is the number of
    retries *after* the initial attempt.
    """

    max_retries: int = 0
    backoff_base: float = 0.5
    backoff_max: float = 30.0
    jitter: float = 0.1

    def __post_init__(self) -> None:
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise ValueError(
                f"max_retries must be a non-negative integer, got {self.max_retries!r}"
            )
        if self.max_retries < 0:
            raise ValueError(
                f"max_retries must be a non-negative integer, got {self.max_retries!r}"
            )
        for name in ("backoff_base", "backoff_max", "jitter"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a non-negative number, got {value!r}")
            number = float(value)
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
            object.__setattr__(self, name, number)


def _validate_markers(label: str, mapping: Mapping[str, TypeMarker] | None) -> dict[str, TypeMarker]:
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise TypeError(
            f"node {label} must be a mapping of names to TypeMarker, got {type(mapping).__name__}"
        )
    result: dict[str, TypeMarker] = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"node {label} keys must be non-empty strings, got {key!r}")
        if not isinstance(value, TypeMarker):
            raise TypeError(f"node {label} entry {key!r} must be a TypeMarker, got {value!r}")
        result[key] = value
    return result


def _normalize_str_tuple(label: str, value: Iterable[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        raise ValueError(f"node {label} must be a sequence of strings, not a single string")
    if not isinstance(value, Iterable):
        raise ValueError(f"node {label} must be an iterable of strings, got {value!r}")
    items = tuple(value)
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"node {label} entries must be non-empty strings, got {item!r}")
    return items


@dataclass(frozen=True)
class NodeSpec:
    """Immutable node declaration: a callable plus execution metadata.

    Calling a :class:`NodeSpec` invokes the wrapped function as
    ``fn(ctx, inputs, config)``. The original callable is available both as
    ``fn`` and ``raw_fn``.
    """

    name: str
    fn: Callable[..., Any]
    version: str = "1"
    inputs: Mapping[str, TypeMarker] = field(default_factory=dict)
    outputs: Mapping[str, TypeMarker] = field(default_factory=dict)
    config_keys: tuple[str, ...] = ()
    executor: str = "local"
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    cache: bool = True
    resources: tuple[str, ...] = ()
    source_fingerprint: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("node name must be a non-empty string")
        if not callable(self.fn):
            raise TypeError(f"node fn must be callable, got {type(self.fn).__name__}")
        if not isinstance(self.version, str):
            object.__setattr__(self, "version", str(self.version))
        if not self.version.strip():
            raise ValueError("node version must be a non-empty string")
        if not isinstance(self.executor, str) or not self.executor.strip():
            raise ValueError("node executor must be a non-empty string")
        if not isinstance(self.retry_policy, RetryPolicy):
            raise TypeError(f"node retry_policy must be a RetryPolicy, got {self.retry_policy!r}")
        if not isinstance(self.cache, bool):
            raise ValueError(f"node cache must be a bool, got {self.cache!r}")

        object.__setattr__(self, "inputs", _validate_markers("inputs", self.inputs))
        object.__setattr__(self, "outputs", _validate_markers("outputs", self.outputs))
        object.__setattr__(
            self, "config_keys", _normalize_str_tuple("config_keys", self.config_keys)
        )
        object.__setattr__(self, "resources", _normalize_str_tuple("resources", self.resources))

        if self.source_fingerprint:
            if not isinstance(self.source_fingerprint, str):
                raise ValueError("node source_fingerprint must be a string")
        else:
            object.__setattr__(self, "source_fingerprint", source_fingerprint(self.fn))

    @property
    def raw_fn(self) -> Callable[..., Any]:
        """The undecorated callable wrapped by this specification."""

        return self.fn

    def __call__(self, ctx: Any, inputs: Mapping[str, Any], config: Mapping[str, Any]) -> Any:
        return self.fn(ctx, inputs, config)


# ---------------------------------------------------------------------------
# Source fingerprinting
# ---------------------------------------------------------------------------


def _safe_repr(value: Any, *, _depth: int = 0) -> str | None:
    """Return a deterministic repr for simple values, or ``None`` if unsafe."""

    if _depth > 8:
        return None
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return repr(value)
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else None
    if isinstance(value, complex):
        if math.isfinite(value.real) and math.isfinite(value.imag):
            return repr(value)
        return None
    if isinstance(value, (list, tuple)):
        parts = [_safe_repr(item, _depth=_depth + 1) for item in value]
        if any(part is None for part in parts):
            return None
        tag = "tuple" if isinstance(value, tuple) else "list"
        return f"{tag}(" + ",".join(part for part in parts if part is not None) + ")"
    if isinstance(value, (set, frozenset)):
        parts = [_safe_repr(item, _depth=_depth + 1) for item in value]
        if any(part is None for part in parts):
            return None
        tag = "frozenset" if isinstance(value, frozenset) else "set"
        return f"{tag}(" + ",".join(sorted(part for part in parts if part is not None)) + ")"
    if isinstance(value, dict):
        items: list[str] = []
        for key, item in value.items():
            rkey = _safe_repr(key, _depth=_depth + 1)
            rval = _safe_repr(item, _depth=_depth + 1)
            if rkey is None or rval is None:
                return None
            items.append(f"{rkey}:{rval}")
        return "{" + ",".join(sorted(items)) + "}"
    return None


def _value_fingerprint(value: Any) -> str:
    safe = _safe_repr(value)
    if safe is not None:
        return safe
    value_type = type(value)
    return f"<unsafe:{value_type.__module__}.{value_type.__qualname__}>"


def _const_fingerprint(value: Any) -> str:
    if hasattr(value, "co_code") and hasattr(value, "co_consts"):
        return "<code:" + _code_fingerprint(value) + ">"
    return _value_fingerprint(value)


def _code_fingerprint(code: Any) -> str:
    parts = [
        f"code={code.co_code.hex()}",
        "consts=[" + ",".join(_const_fingerprint(c) for c in code.co_consts) + "]",
        f"names={code.co_names!r}",
        f"varnames={code.co_varnames!r}",
        f"freevars={code.co_freevars!r}",
        f"cellvars={code.co_cellvars!r}",
        f"argcount={code.co_argcount}",
        f"posonly={getattr(code, 'co_posonlyargcount', 0)}",
        f"kwonly={code.co_kwonlyargcount}",
        f"flags={code.co_flags}",
    ]
    return ";".join(parts)


def source_fingerprint(fn: Callable[..., Any]) -> str:
    """Return a stable SHA-256 hex fingerprint for a node callable.

    The fingerprint combines module/qualname metadata, normalized source when
    available (falling back to code-object metadata such as bytecode, constants
    and names), default arguments and safely repr-able closure values. It is
    deterministic across processes and re-runs for the same Python runtime.
    """

    fn_type = type(fn)
    parts: list[tuple[str, str]] = [
        ("v", "1"),
        ("type", f"{fn_type.__module__}.{fn_type.__qualname__}"),
        ("module", str(getattr(fn, "__module__", "") or "")),
        (
            "qualname",
            str(getattr(fn, "__qualname__", getattr(fn, "__name__", "")) or ""),
        ),
    ]

    raw_source: str | None
    try:
        raw_source = inspect.getsource(fn)
    except (OSError, TypeError):
        raw_source = None
    if raw_source is not None:
        normalized = (
            textwrap.dedent(raw_source).replace("\r\n", "\n").replace("\r", "\n").strip()
        )
        parts.append(("source", normalized))
    else:
        parts.append(("nosource", "1"))

    code = getattr(fn, "__code__", None)
    if code is not None:
        parts.append(("code", _code_fingerprint(code)))
    else:
        parts.append(("callable", _value_fingerprint(fn)))

    defaults = getattr(fn, "__defaults__", None)
    if defaults:
        parts.append(("defaults", ",".join(_value_fingerprint(v) for v in defaults)))
    kwdefaults = getattr(fn, "__kwdefaults__", None)
    if kwdefaults:
        kw_items = ",".join(
            f"{key}={_value_fingerprint(value)}" for key, value in sorted(kwdefaults.items())
        )
        parts.append(("kwdefaults", kw_items))

    closure = getattr(fn, "__closure__", None)
    freevars = getattr(code, "co_freevars", ()) if code is not None else ()
    if closure:
        closure_items: list[str] = []
        for name, cell in zip(freevars, closure, strict=False):
            try:
                value = cell.cell_contents
            except ValueError:
                closure_items.append(f"{name}=<empty>")
                continue
            closure_items.append(f"{name}={_value_fingerprint(value)}")
        parts.append(("closure", ",".join(closure_items)))

    digest = hashlib.sha256()
    for label, text in parts:
        encoded = text.encode("utf-8", errors="surrogatepass")
        digest.update(label.encode("ascii"))
        digest.update(b":")
        digest.update(str(len(encoded)).encode("ascii"))
        digest.update(b":")
        digest.update(encoded)
        digest.update(b"\n")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------


def node(
    fn: Callable[..., Any] | str | None = None,
    /,
    *,
    name: str | None = None,
    version: str = "1",
    inputs: Mapping[str, TypeMarker] | None = None,
    outputs: Mapping[str, TypeMarker] | None = None,
    config_keys: Iterable[str] = (),
    executor: str = "local",
    retries: int | None = None,
    retry_policy: RetryPolicy | None = None,
    cache: bool = True,
    resources: Iterable[str] = (),
) -> Any:
    """Declare a :class:`NodeSpec`, usable as ``@node`` or ``@node(...)``."""

    if isinstance(fn, str):
        if name is not None:
            raise TypeError("node name was specified both positionally and by keyword")
        name = fn
        fn = None
    if fn is not None and not callable(fn):
        raise TypeError(f"@node expects a callable, got {type(fn).__name__}")

    if retries is not None and retry_policy is not None:
        raise ValueError("pass either retries or retry_policy, not both")
    if retry_policy is None:
        if retries is None:
            retry_policy = RetryPolicy()
        else:
            if isinstance(retries, bool) or not isinstance(retries, int):
                raise ValueError(f"retries must be a non-negative integer, got {retries!r}")
            retry_policy = RetryPolicy(max_retries=retries)
    elif not isinstance(retry_policy, RetryPolicy):
        raise TypeError("retry_policy must be a RetryPolicy")

    def decorate(func: Callable[..., Any]) -> NodeSpec:
        if not callable(func):
            raise TypeError(f"@node expects a callable, got {type(func).__name__}")
        resolved_name = name if name is not None else getattr(func, "__name__", "")
        return NodeSpec(
            name=resolved_name,
            fn=func,
            version=version,
            inputs=inputs or {},
            outputs=outputs or {},
            config_keys=config_keys,  # type: ignore[arg-type]
            executor=executor,
            retry_policy=retry_policy,
            cache=cache,
            resources=resources,  # type: ignore[arg-type]
        )

    if fn is not None:
        return decorate(fn)
    return decorate
