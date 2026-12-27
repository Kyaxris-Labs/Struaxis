"""Plugin discovery through Python entry points.

Plugins are discovered from three entry point groups:

* ``struaxis.pipelines``: pipeline factories loaded for ``--pipeline <name>``.
* ``struaxis.executors``: custom executor handlers for ``@node(executor=...)``.
* ``struaxis.adapters``: adapter plugins (reported by ``struaxis plugins``).

Discovery never executes plugin code. Listing entry points reports malformed
entries with a safe ``error`` message and preserves duplicate names instead of
silently collapsing them.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Mapping
from typing import Any

from struaxis.core.errors import StruaxisError

PIPELINE_GROUP = "struaxis.pipelines"
EXECUTOR_GROUP = "struaxis.executors"
ADAPTER_GROUP = "struaxis.adapters"
PLUGIN_GROUPS: tuple[str, ...] = (PIPELINE_GROUP, EXECUTOR_GROUP, ADAPTER_GROUP)


class PluginError(StruaxisError):
    """A plugin entry point could not be discovered or loaded."""


class PluginNotFoundError(PluginError):
    """No plugin entry point matched the requested name."""


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    try:
        text = str(value)
    except Exception:  # pragma: no cover - defensive against hostile objects
        return None
    return text if text.strip() else None


def _raw_field(raw: Any, name: str) -> Any:
    if isinstance(raw, Mapping):
        try:
            return raw.get(name)
        except Exception:
            return None
    try:
        return getattr(raw, name)
    except Exception:
        return None


def _package_name(raw: Any) -> str | None:
    if isinstance(raw, Mapping):
        for key in ("package", "dist", "distribution"):
            value = raw.get(key)
            if value not in (None, ""):
                if isinstance(value, Mapping):
                    for metadata_key in ("Name", "name"):
                        name = value.get(metadata_key)
                        if name not in (None, ""):
                            return str(name)
                    continue
                return _string_or_none(value)
        return None
    package = _raw_field(raw, "package")
    if package not in (None, ""):
        return _string_or_none(package)
    dist = _raw_field(raw, "dist")
    if dist is None:
        return None
    metadata = _raw_field(dist, "metadata")
    if metadata is not None:
        try:
            name = metadata.get("Name")
        except Exception:
            name = _raw_field(metadata, "name")
        if name not in (None, ""):
            return _string_or_none(name)
    return _string_or_none(_raw_field(dist, "name"))


def _value_error(value: str | None) -> str | None:
    if value is None:
        return "missing entry point value"
    spec = value.strip()
    if not spec:
        return "missing entry point value"
    if "[" in spec:
        base, _, rest = spec.partition("[")
        if not rest.rstrip().endswith("]"):
            return "malformed entry point value"
        extras = rest.rstrip()[:-1].strip()
        if not extras:
            return "malformed entry point value"
        spec = base.strip()
    parts = spec.split(":")
    if len(parts) > 2:
        return "malformed entry point value"
    module = parts[0].strip()
    if not module or not all(part.isidentifier() for part in module.split(".")):
        return "malformed entry point module"
    if len(parts) == 2:
        attr = parts[1].strip()
        if not attr or not all(part.isidentifier() for part in attr.split(".")):
            return "malformed entry point attribute"
    return None


def _entry_record(group: str, raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        if "=" in raw:
            raw_name, raw_value = raw.split("=", 1)
            name = _string_or_none(raw_name)
            value = _string_or_none(raw_value)
        else:
            name = _string_or_none(raw)
            value = None
    else:
        name = _string_or_none(_raw_field(raw, "name"))
        value = _string_or_none(_raw_field(raw, "value"))

    package = _package_name(raw)
    errors: list[str] = []
    existing_error = _string_or_none(_raw_field(raw, "error"))
    if existing_error is not None:
        errors.append(existing_error)
    if name is None:
        errors.append("missing entry point name")
    value_problem = _value_error(value)
    if value_problem is not None:
        errors.append(value_problem)
    return {
        "group": group,
        "name": name,
        "value": value,
        "package": package,
        "error": "; ".join(errors) if errors else None,
    }


def _call_entry_points(group: str) -> list[Any]:
    """Read raw entry points for ``group`` across importlib.metadata APIs."""

    entry_points_fn: Any = importlib.metadata.entry_points
    try:
        selected = entry_points_fn(group=group)
    except TypeError:
        all_points = entry_points_fn()
        select = getattr(all_points, "select", None)
        if callable(select):
            selected = select(group=group)
        elif isinstance(all_points, Mapping):
            selected = all_points.get(group, ())
        else:
            selected = [
                entry
                for entry in all_points
                if _raw_field(entry, "group") == group
            ]
    if isinstance(selected, Mapping):
        selected = selected.get(group, ())
    if selected is None:
        return []
    try:
        entries = list(selected)
    except TypeError as exc:
        raise PluginError(f"entry points for group {group!r} are not iterable") from exc

    filtered: list[Any] = []
    for entry in entries:
        explicit_group = None if isinstance(entry, str) else _raw_field(entry, "group")
        if explicit_group is not None and explicit_group != group:
            continue
        filtered.append(entry)
    return filtered


def _discover_entries(group: str) -> list[tuple[dict[str, Any], Any]]:
    try:
        raw_entries = _call_entry_points(group)
    except Exception as exc:  # noqa: BLE001 - discovery errors are reported, not raised
        record = {
            "group": group,
            "name": None,
            "value": None,
            "package": None,
            "error": f"entry point discovery failed: {type(exc).__name__}: {exc}",
        }
        return [(record, None)]
    discovered: list[tuple[dict[str, Any], Any]] = []
    for raw in raw_entries:
        record = _entry_record(group, raw)
        discovered.append((record, raw))
    discovered.sort(
        key=lambda item: (
            str(item[0].get("name") or ""),
            str(item[0].get("value") or ""),
        )
    )
    return discovered


def discover_entry_points(group: str) -> list[dict[str, Any]]:
    """Return discovered entry point records for ``group``.

    Each record contains ``group``, ``name``, ``value``, ``package`` and
    ``error``. Malformed entries and discovery failures are represented as
    records with an ``error`` message rather than raising. Duplicate names are
    all returned.
    """

    return [record for record, _raw in _discover_entries(group)]


def list_plugins() -> dict[str, list[dict[str, Any]]]:
    """Return discovered entry point records grouped by plugin group."""

    return {group: discover_entry_points(group) for group in PLUGIN_GROUPS}


def _load_entry(raw: Any, record: Mapping[str, Any]) -> Any:
    loader = None
    if not isinstance(raw, (str, Mapping)):
        loader = _raw_field(raw, "load")
    if callable(loader):
        try:
            return loader()
        except Exception as exc:  # noqa: BLE001 - sanitized plugin error
            raise PluginError(
                f"failed to load plugin {record.get('name')!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    value = record.get("value")
    if not isinstance(value, str):
        raise PluginError(f"plugin {record.get('name')!r} has no loadable value")
    spec = value.strip()
    if "[" in spec:
        spec = spec.partition("[")[0].strip()
    if ":" in spec:
        module_name, attr_path = spec.split(":", 1)
    else:
        module_name, attr_path = spec, ""
    try:
        loaded: Any = importlib.import_module(module_name.strip())
        attr_path = attr_path.strip()
        if attr_path:
            for part in attr_path.split("."):
                loaded = getattr(loaded, part)
    except Exception as exc:  # noqa: BLE001 - sanitized plugin error
        raise PluginError(
            f"failed to load plugin {record.get('name')!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return loaded


def load_pipeline_factory(name: str) -> Any:
    """Load and return the callable pipeline factory for plugin ``name``."""

    if not isinstance(name, str) or not name.strip():
        raise PluginError("pipeline plugin name must be a non-empty string")
    wanted = name.strip()
    candidates = [
        (record, raw)
        for record, raw in _discover_entries(PIPELINE_GROUP)
        if record.get("name") == wanted
    ]
    if not candidates:
        raise PluginNotFoundError(f"pipeline plugin not found: {wanted!r}")
    if len(candidates) > 1:
        values = ", ".join(str(record.get("value")) for record, _raw in candidates)
        raise PluginError(
            f"duplicate pipeline plugin entries for {wanted!r}: {values}"
        )
    record, raw = candidates[0]
    if record.get("error"):
        raise PluginError(f"pipeline plugin {wanted!r} is invalid: {record['error']}")
    factory = _load_entry(raw, record)
    if not callable(factory):
        raise PluginError(
            f"pipeline plugin {wanted!r} is not callable (value={record.get('value')!r})"
        )
    return factory


def _is_executor_handler(handler: Any) -> bool:
    if callable(handler):
        return True
    return callable(_raw_field(handler, "execute"))


def discover_executors() -> dict[str, Any]:
    """Load valid ``struaxis.executors`` entry points as a name -> handler map.

    Malformed or unloadable individual entries are skipped so one bad plugin
    cannot disable the CLI. Duplicate names among loadable handlers are
    reported with :class:`PluginError` instead of silently picking one.
    """

    discovered: dict[str, Any] = {}
    duplicate_names: set[str] = set()
    for record, raw in _discover_entries(EXECUTOR_GROUP):
        name = record.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        if record.get("error"):
            continue
        try:
            handler = _load_entry(raw, record)
        except PluginError:
            continue
        if not _is_executor_handler(handler):
            continue
        if name in discovered or name in duplicate_names:
            duplicate_names.add(name)
            discovered.pop(name, None)
            continue
        discovered[name] = handler
    if duplicate_names:
        names = ", ".join(sorted(duplicate_names))
        raise PluginError(f"duplicate executor plugin entries: {names}")
    return discovered


__all__ = [
    "ADAPTER_GROUP",
    "EXECUTOR_GROUP",
    "PIPELINE_GROUP",
    "PLUGIN_GROUPS",
    "PluginError",
    "PluginNotFoundError",
    "discover_entry_points",
    "discover_executors",
    "list_plugins",
    "load_pipeline_factory",
]
