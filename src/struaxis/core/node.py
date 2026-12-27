"""Node declarations, retry policies and source fingerprinting."""

from __future__ import annotations

import hashlib
import inspect
import math
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from struaxis.core.types import JSON, TypeKind, TypeMarker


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
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"node {label} must be a sequence of strings, not {type(value).__name__}")
    if not isinstance(value, Iterable):
        raise ValueError(f"node {label} must be an iterable of strings, got {value!r}")
    items = tuple(value)
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"node {label} entries must be non-empty strings, got {item!r}")
    return items


def _validate_timeout_seconds(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"node timeout_seconds must be a positive finite number or None, got {value!r}"
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            f"node timeout_seconds must be a positive finite number or None, got {value!r}"
        )
    return number


def _resolve_retry_policy(
    retries: int | None, retry_policy: RetryPolicy | None
) -> RetryPolicy:
    if retries is not None and retry_policy is not None:
        raise ValueError("pass either retries or retry_policy, not both")
    if retry_policy is None:
        if retries is None:
            return RetryPolicy()
        if isinstance(retries, bool) or not isinstance(retries, int):
            raise ValueError(f"retries must be a non-negative integer, got {retries!r}")
        return RetryPolicy(max_retries=retries)
    if not isinstance(retry_policy, RetryPolicy):
        raise TypeError("retry_policy must be a RetryPolicy")
    return retry_policy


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
    source_files: Sequence[str] = ()
    config_files: Sequence[str] = ()
    env_keys: Sequence[str] = ()
    timeout_seconds: float | None = None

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
        object.__setattr__(
            self, "source_files", _normalize_str_tuple("source_files", self.source_files)
        )
        object.__setattr__(
            self, "config_files", _normalize_str_tuple("config_files", self.config_files)
        )
        object.__setattr__(self, "env_keys", _normalize_str_tuple("env_keys", self.env_keys))
        object.__setattr__(self, "timeout_seconds", _validate_timeout_seconds(self.timeout_seconds))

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


_FINGERPRINT_VERSION = "2"
_MAX_FINGERPRINT_DEPTH = 4
_MAX_REFERENCED_GLOBALS = 128


def _normalized_source_text(text: str) -> str:
    return textwrap.dedent(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def _module_source_digest(fn: Any) -> str | None:
    """Return a path-free digest of the defining module's source file when readable."""

    path_value: Any = None
    try:
        path_value = inspect.getsourcefile(fn)
    except (OSError, TypeError):
        path_value = None
    if not path_value:
        code = getattr(fn, "__code__", None)
        if code is not None:
            path_value = getattr(code, "co_filename", None)
    if not path_value:
        return None
    text_path = str(path_value)
    if not text_path or text_path.startswith("<"):
        return None
    try:
        path = Path(text_path)
        if not path.is_file():
            return None
        raw = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8", errors="surrogatepass")).hexdigest()


def _code_names(code: Any, _seen: set[int] | None = None) -> set[str]:
    if _seen is None:
        _seen = set()
    ident = id(code)
    if ident in _seen:
        return set()
    _seen.add(ident)
    names = {str(name) for name in (getattr(code, "co_names", ()) or ())}
    for const in getattr(code, "co_consts", ()) or ():
        if hasattr(const, "co_code") and hasattr(const, "co_consts"):
            names.update(_code_names(const, _seen))
    return names


def _type_identity(value: Any) -> str:
    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"


def _callable_label(value: Any) -> str:
    module = str(getattr(value, "__module__", "") or "")
    qualname = str(getattr(value, "__qualname__", getattr(value, "__name__", "")) or "")
    if module and qualname:
        return f"{module}.{qualname}"
    return qualname or module or _type_identity(value)


def _function_global_fingerprint(
    value: Any, defining_module: str, depth: int, seen: frozenset[int]
) -> str:
    func = value.__func__ if inspect.ismethod(value) else value
    ident = id(func)
    label = _callable_label(func)
    if ident in seen:
        return f"<cycle:fn:{label}>"
    code = getattr(func, "__code__", None)
    parts = [f"fn:{label}"]
    same_module = str(getattr(func, "__module__", "") or "") == defining_module
    if same_module and depth <= _MAX_FINGERPRINT_DEPTH and code is not None:
        try:
            raw_source = inspect.getsource(func)
        except (OSError, TypeError):
            raw_source = None
        if raw_source is not None:
            parts.append("source=" + _normalized_source_text(raw_source))
        else:
            parts.append("nosource")
        parts.append("code=" + _code_fingerprint(code))
        next_seen = seen | {ident}
        globals_map = getattr(func, "__globals__", None)
        if isinstance(globals_map, Mapping):
            ref_parts: list[str] = []
            names = sorted(_code_names(code))
            for name in names[:_MAX_REFERENCED_GLOBALS]:
                if name not in globals_map:
                    continue
                ref_value = globals_map[name]
                if ref_value is func or ref_value is value:
                    continue
                ref_parts.append(
                    f"{name}="
                    + _global_fingerprint(
                        ref_value, defining_module, depth + 1, next_seen
                    )
                )
            if len(names) > _MAX_REFERENCED_GLOBALS:
                ref_parts.append(f"...<{len(names) - _MAX_REFERENCED_GLOBALS} more>")
            if ref_parts:
                parts.append("refs=" + ";".join(ref_parts))
    else:
        if code is not None:
            parts.append("code=" + _code_fingerprint(code))
        else:
            parts.append("callable=" + _type_identity(func))
    return "|".join(parts)


def _class_global_fingerprint(
    value: type, defining_module: str, depth: int, seen: frozenset[int]
) -> str:
    ident = id(value)
    label = _callable_label(value)
    if ident in seen:
        return f"<cycle:class:{label}>"
    same_module = str(getattr(value, "__module__", "") or "") == defining_module
    parts = [f"class:{label}"]
    bases = sorted(
        _callable_label(base)
        for base in (getattr(value, "__bases__", ()) or ())
        if base is not object
    )
    if bases:
        parts.append("bases=" + ",".join(bases))
    if same_module and depth <= _MAX_FINGERPRINT_DEPTH:
        try:
            raw_source = inspect.getsource(value)
        except (OSError, TypeError):
            raw_source = None
        if raw_source is not None:
            parts.append("source=" + _normalized_source_text(raw_source))
        try:
            members: Mapping[str, Any] = vars(value)
        except TypeError:
            members = {}
        member_parts: list[str] = []
        for name in sorted(k for k in members if isinstance(k, str)):
            member = members[name]
            if isinstance(member, (staticmethod, classmethod)):
                member = member.__func__
            if inspect.isfunction(member) or inspect.ismethod(member):
                member_func = member.__func__ if inspect.ismethod(member) else member
                code = getattr(member_func, "__code__", None)
                if code is not None:
                    member_parts.append(f"{name}={_code_fingerprint(code)}")
        if member_parts:
            parts.append("methods=" + ";".join(member_parts))
    return "|".join(parts)


def _global_fingerprint(
    value: Any, defining_module: str, depth: int, seen: frozenset[int]
) -> str:
    if depth > _MAX_FINGERPRINT_DEPTH:
        return f"<max-depth:{_type_identity(value)}>"
    if inspect.isfunction(value) or inspect.ismethod(value):
        return _function_global_fingerprint(value, defining_module, depth, seen)
    if isinstance(value, type):
        return _class_global_fingerprint(value, defining_module, depth, seen)
    if inspect.ismodule(value):
        return f"module:{getattr(value, '__name__', '')}"
    if inspect.isbuiltin(value):
        return f"builtin:{_callable_label(value)}"
    safe = _safe_repr(value)
    if safe is not None:
        return f"value:{safe}"
    if callable(value):
        return f"callable:{_callable_label(value)}"
    return f"object:{_type_identity(value)}"


def _closure_or_default_fingerprint(value: Any, module_name: str) -> str:
    if inspect.isfunction(value) or inspect.ismethod(value) or isinstance(value, type):
        try:
            return _global_fingerprint(value, module_name, 1, frozenset())
        except Exception:  # pragma: no cover - defensive for exotic objects
            return _value_fingerprint(value)
    return _value_fingerprint(value)


def source_fingerprint(fn: Callable[..., Any]) -> str:
    """Return a stable SHA-256 hex fingerprint for a node callable.

    The fingerprint combines module/qualname metadata, a path-free digest of
    the defining module's source file when readable, normalized function source
    (falling back to code-object metadata such as bytecode, constants and
    names), bounded fingerprints of referenced module globals/helper
    functions/classes, default arguments and safely repr-able closure values.
    It is deterministic across processes and re-runs for the same Python
    runtime, and never embeds absolute source paths or memory locations.
    """

    fn_type = type(fn)
    module_name = str(getattr(fn, "__module__", "") or "")
    parts: list[tuple[str, str]] = [
        ("v", _FINGERPRINT_VERSION),
        ("type", f"{fn_type.__module__}.{fn_type.__qualname__}"),
        ("module", module_name),
        (
            "qualname",
            str(getattr(fn, "__qualname__", getattr(fn, "__name__", "")) or ""),
        ),
    ]

    module_digest = _module_source_digest(fn)
    if module_digest is not None:
        parts.append(("module_source", module_digest))
    else:
        parts.append(("no_module_source", "1"))

    raw_source: str | None
    try:
        raw_source = inspect.getsource(fn)
    except (OSError, TypeError):
        raw_source = None
    if raw_source is not None:
        parts.append(("source", _normalized_source_text(raw_source)))
    else:
        parts.append(("nosource", "1"))

    code = getattr(fn, "__code__", None)
    if code is not None:
        parts.append(("code", _code_fingerprint(code)))
        globals_map = getattr(fn, "__globals__", None)
        if isinstance(globals_map, Mapping):
            names = sorted(_code_names(code))
            referenced: list[str] = []
            seen = frozenset({id(fn)})
            for name in names[:_MAX_REFERENCED_GLOBALS]:
                if name not in globals_map:
                    continue
                value = globals_map[name]
                if value is fn:
                    continue
                referenced.append(
                    f"{name}=" + _global_fingerprint(value, module_name, 1, seen)
                )
            if len(names) > _MAX_REFERENCED_GLOBALS:
                referenced.append(f"...<{len(names) - _MAX_REFERENCED_GLOBALS} more>")
            if referenced:
                parts.append(("globals", ";".join(referenced)))
        else:
            parts.append(("globals", "none"))
    else:
        parts.append(("callable", _value_fingerprint(fn)))

    defaults = getattr(fn, "__defaults__", None)
    if defaults:
        parts.append(
            (
                "defaults",
                ",".join(_closure_or_default_fingerprint(v, module_name) for v in defaults),
            )
        )
    kwdefaults = getattr(fn, "__kwdefaults__", None)
    if kwdefaults:
        kw_items = ",".join(
            f"{key}={_closure_or_default_fingerprint(value, module_name)}"
            for key, value in sorted(kwdefaults.items())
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
            closure_items.append(
                f"{name}={_closure_or_default_fingerprint(value, module_name)}"
            )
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
    source_files: Iterable[str] = (),
    config_files: Iterable[str] = (),
    env_keys: Iterable[str] = (),
    timeout_seconds: float | None = None,
) -> Any:
    """Declare a :class:`NodeSpec`, usable as ``@node`` or ``@node(...)``.

    ``timeout_seconds`` bounds each execution attempt. In-process executors
    (``local`` and custom Python executors) stop waiting promptly on timeout
    but cannot forcibly kill a running Python thread; use
    ``executor="subprocess"`` when a hard kill is required.
    """

    if isinstance(fn, str):
        if name is not None:
            raise TypeError("node name was specified both positionally and by keyword")
        name = fn
        fn = None
    if fn is not None and not callable(fn):
        raise TypeError(f"@node expects a callable, got {type(fn).__name__}")
    resolved_policy = _resolve_retry_policy(retries, retry_policy)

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
            retry_policy=resolved_policy,
            cache=cache,
            resources=resources,  # type: ignore[arg-type]
            source_files=source_files,  # type: ignore[arg-type]
            config_files=config_files,  # type: ignore[arg-type]
            env_keys=env_keys,  # type: ignore[arg-type]
            timeout_seconds=timeout_seconds,
        )

    if fn is not None:
        return decorate(fn)
    return decorate


@dataclass(frozen=True)
class MapNodeSpec(NodeSpec):
    """Node specification for per-item parallel map execution.

    The wrapped callable has signature ``fn(ctx, item, config)`` and is invoked
    once per item with bounded thread-pool concurrency. Each item result must
    be JSON-serializable; the node produces one JSON/``Value`` output whose
    value is the list of item results in input order. In-process threads cannot
    be forcibly killed on timeout; use an ordinary ``subprocess`` node when a
    hard kill is required.
    """

    max_concurrency: int = 4
    items_input: str = "items"
    results_output: str = "results"

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            isinstance(self.max_concurrency, bool)
            or not isinstance(self.max_concurrency, int)
            or self.max_concurrency < 1
        ):
            raise ValueError(
                f"map_node max_concurrency must be an integer >= 1, got {self.max_concurrency!r}"
            )
        if not isinstance(self.items_input, str) or not self.items_input.strip():
            raise ValueError("map_node items_input must be a non-empty string")
        if not isinstance(self.results_output, str) or not self.results_output.strip():
            raise ValueError("map_node results_output must be a non-empty string")
        if len(self.inputs) != 1:
            raise ValueError(
                f"map_node must declare exactly one input, got {len(self.inputs)}"
            )
        if len(self.outputs) != 1:
            raise ValueError(
                f"map_node must declare exactly one output, got {len(self.outputs)}"
            )
        input_key = next(iter(self.inputs))
        output_key = next(iter(self.outputs))
        if input_key != self.items_input:
            if self.items_input == "items":
                object.__setattr__(self, "items_input", input_key)
            else:
                raise ValueError(
                    f"map_node items_input {self.items_input!r} does not match declared "
                    f"input {input_key!r}"
                )
        if output_key != self.results_output:
            if self.results_output == "results":
                object.__setattr__(self, "results_output", output_key)
            else:
                raise ValueError(
                    f"map_node results_output {self.results_output!r} does not match declared "
                    f"output {output_key!r}"
                )
        output_marker = self.outputs[output_key]
        if output_marker.kind not in (TypeKind.JSON, TypeKind.VALUE):
            raise ValueError(
                "map_node output must use a JSON or Value type marker, "
                f"got {output_marker.kind.value!r}"
            )


def map_node(
    fn: Callable[..., Any] | str | None = None,
    /,
    *,
    name: str | None = None,
    version: str = "1",
    inputs: Mapping[str, TypeMarker] | None = None,
    outputs: Mapping[str, TypeMarker] | None = None,
    items_input: str | None = None,
    results_output: str | None = None,
    config_keys: Iterable[str] = (),
    executor: str = "local",
    retries: int | None = None,
    retry_policy: RetryPolicy | None = None,
    cache: bool = True,
    resources: Iterable[str] = (),
    max_concurrency: int = 4,
    source_files: Iterable[str] = (),
    config_files: Iterable[str] = (),
    env_keys: Iterable[str] = (),
    timeout_seconds: float | None = None,
) -> Any:
    """Declare a :class:`MapNodeSpec`, usable as ``@map_node`` or ``@map_node(...)``.

    Contract:
    - ``inputs`` must declare exactly one input; if omitted it defaults to
      ``{"items": JSON}`` (override the name with ``items_input="..."``).
    - ``outputs`` must declare exactly one ``JSON`` or ``Value`` output; if
      omitted it defaults to ``{"results": JSON}`` (override with
      ``results_output="..."``).
    - The decorated callable is invoked as ``fn(ctx, item, config)`` for each
      element of the input list and must return a JSON-serializable value.
    - The node returns ``{"results": [...]}`` in input order. Per-item results
      are cached under ``<Engine.home>/map_cache`` keyed by item content and
      the node signature/config subset/dependency hashes.
    """

    if isinstance(fn, str):
        if name is not None:
            raise TypeError("node name was specified both positionally and by keyword")
        name = fn
        fn = None
    if fn is not None and not callable(fn):
        raise TypeError(f"@map_node expects a callable, got {type(fn).__name__}")

    for label, value in (("items_input", items_input), ("results_output", results_output)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"map_node {label} must be a non-empty string, got {value!r}")

    if inputs is None:
        resolved_inputs: Mapping[str, TypeMarker] = {(items_input or "items"): JSON}
    else:
        if not isinstance(inputs, Mapping):
            raise TypeError(
                f"map_node inputs must be a mapping of names to TypeMarker, got {type(inputs).__name__}"
            )
        if len(inputs) != 1:
            raise ValueError(
                f"map_node inputs must declare exactly one input, got {len(inputs)}"
            )
        if items_input is not None and next(iter(inputs)) != items_input:
            raise ValueError(
                "map_node items_input must match the single declared input key"
            )
        resolved_inputs = inputs

    if outputs is None:
        resolved_outputs: Mapping[str, TypeMarker] = {(results_output or "results"): JSON}
    else:
        if not isinstance(outputs, Mapping):
            raise TypeError(
                f"map_node outputs must be a mapping of names to TypeMarker, got {type(outputs).__name__}"
            )
        if len(outputs) != 1:
            raise ValueError(
                f"map_node outputs must declare exactly one output, got {len(outputs)}"
            )
        only_output_key = next(iter(outputs))
        if results_output is not None and only_output_key != results_output:
            raise ValueError(
                "map_node results_output must match the single declared output key"
            )
        only_output_marker = outputs[only_output_key]
        if isinstance(only_output_marker, TypeMarker) and only_output_marker.kind not in (
            TypeKind.JSON,
            TypeKind.VALUE,
        ):
            raise ValueError(
                "map_node output must use a JSON or Value type marker, "
                f"got {only_output_marker.kind.value!r}"
            )
        resolved_outputs = outputs

    input_key = next(iter(resolved_inputs))
    output_key = next(iter(resolved_outputs))
    resolved_policy = _resolve_retry_policy(retries, retry_policy)

    def decorate(func: Callable[..., Any]) -> MapNodeSpec:
        if not callable(func):
            raise TypeError(f"@map_node expects a callable, got {type(func).__name__}")
        resolved_name = name if name is not None else getattr(func, "__name__", "")
        return MapNodeSpec(
            name=resolved_name,
            fn=func,
            version=version,
            inputs=resolved_inputs,
            outputs=resolved_outputs,
            items_input=input_key,
            results_output=output_key,
            config_keys=config_keys,  # type: ignore[arg-type]
            executor=executor,
            retry_policy=resolved_policy,
            cache=cache,
            resources=resources,  # type: ignore[arg-type]
            max_concurrency=max_concurrency,
            source_files=source_files,  # type: ignore[arg-type]
            config_files=config_files,  # type: ignore[arg-type]
            env_keys=env_keys,  # type: ignore[arg-type]
            timeout_seconds=timeout_seconds,
        )

    if fn is not None:
        return decorate(fn)
    return decorate
