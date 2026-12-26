"""Generic directed acyclic graph with deterministic topological ordering."""

from __future__ import annotations

import heapq
import re
from collections.abc import Iterable

from struaxis.core.errors import DagValidationError

_SAFE_MERMAID_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MERMAID_RESERVED = {
    "class",
    "classdef",
    "click",
    "direction",
    "end",
    "flowchart",
    "graph",
    "linkstyle",
    "style",
    "subgraph",
}


class Graph:
    """A DAG declaration over named nodes and ``(source, target)`` edges.

    Construction never raises for structural problems; call :meth:`validate`
    (or any method that requires a valid DAG) to surface them as
    :class:`DagValidationError`.
    """

    def __init__(self, nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> None:
        self.nodes: tuple[str, ...] = tuple(nodes)
        self.edges: tuple[tuple[str, str], ...] = tuple((source, target) for source, target in edges)

    # -- validation ---------------------------------------------------------

    def _index(self) -> dict[str, int]:
        index: dict[str, int] = {}
        for position, name in enumerate(self.nodes):
            index.setdefault(name, position)
        return index

    def _kahn(self) -> tuple[list[str], list[str]]:
        index = self._index()
        order_nodes = list(index)
        successors: dict[str, set[str]] = {name: set() for name in order_nodes}
        indegree: dict[str, int] = {name: 0 for name in order_nodes}
        seen_edges: set[tuple[str, str]] = set()
        for source, target in self.edges:
            if source not in index or target not in index:
                continue
            edge = (source, target)
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            successors[source].add(target)
            indegree[target] += 1

        ready: list[tuple[int, str]] = [
            (index[name], name) for name in order_nodes if indegree[name] == 0
        ]
        heapq.heapify(ready)
        order: list[str] = []
        while ready:
            _, name = heapq.heappop(ready)
            order.append(name)
            for child in sorted(successors[name], key=lambda item: index[item]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    heapq.heappush(ready, (index[child], child))
        remaining = [name for name in order_nodes if indegree[name] > 0]
        return order, remaining

    def validate(self) -> None:
        """Raise :class:`DagValidationError` if the graph is not a valid DAG."""

        seen: set[str] = set()
        duplicates: list[str] = []
        for name in self.nodes:
            if name in seen:
                if name not in duplicates:
                    duplicates.append(str(name))
            else:
                seen.add(name)
        if duplicates:
            raise DagValidationError(f"duplicate node names: {', '.join(duplicates)}")

        for source, target in self.edges:
            if source not in seen:
                raise DagValidationError(
                    f"edge {source!r} -> {target!r} references unknown node {source!r}"
                )
            if target not in seen:
                raise DagValidationError(
                    f"edge {source!r} -> {target!r} references unknown node {target!r}"
                )
        for source, target in self.edges:
            if source == target:
                raise DagValidationError(f"self-loop on node {source!r}")

        _, remaining = self._kahn()
        if remaining:
            raise DagValidationError(
                "cycle detected involving nodes: " + ", ".join(str(name) for name in remaining)
            )

    # -- queries ------------------------------------------------------------

    def topological_order(self) -> list[str]:
        """Return a deterministic topological order of all nodes.

        Ties between ready nodes are resolved by their insertion order in
        ``nodes``.
        """

        self.validate()
        order, _ = self._kahn()
        return order

    def downstream(self, name: str) -> list[str]:
        """Return direct successors of ``name`` in node insertion order."""

        index = self._index()
        if name not in index:
            raise KeyError(f"unknown node: {name!r}")
        result: set[str] = set()
        for source, target in self.edges:
            if source == name and target in index:
                result.add(target)
        return sorted(result, key=lambda item: index[item])

    def upstream(self, name: str) -> list[str]:
        """Return direct predecessors of ``name`` in node insertion order."""

        index = self._index()
        if name not in index:
            raise KeyError(f"unknown node: {name!r}")
        result: set[str] = set()
        for source, target in self.edges:
            if target == name and source in index:
                result.add(source)
        return sorted(result, key=lambda item: index[item])

    # -- rendering ----------------------------------------------------------

    @staticmethod
    def _dot_quote(value: str) -> str:
        escaped = (
            str(value)
            .replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
        )
        return f'"{escaped}"'

    def to_dot(self) -> str:
        """Render the graph as Graphviz DOT."""

        lines = ["digraph struaxis {", "    rankdir=LR;"]
        seen_nodes: set[str] = set()
        for name in self.nodes:
            if name in seen_nodes:
                continue
            seen_nodes.add(name)
            lines.append(f"    {self._dot_quote(name)};")
        seen_edges: set[tuple[str, str]] = set()
        for source, target in self.edges:
            if (source, target) in seen_edges:
                continue
            seen_edges.add((source, target))
            lines.append(f"    {self._dot_quote(source)} -> {self._dot_quote(target)};")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def to_mermaid(self) -> str:
        """Render the graph as a Mermaid flowchart."""

        lines = ["flowchart TD"]
        ids: dict[str, str] = {}
        used_ids: set[str] = set()
        for position, name in enumerate(self.nodes):
            if name in ids:
                continue
            if (
                _SAFE_MERMAID_ID.match(name)
                and name.lower() not in _MERMAID_RESERVED
                and name not in used_ids
            ):
                node_id = name
            else:
                node_id = f"n{position}"
                while node_id in used_ids:
                    node_id += "_"
            ids[name] = node_id
            used_ids.add(node_id)
            label = str(name).replace('"', "#quot;").replace("\n", " ")
            lines.append(f'    {node_id}["{label}"]')

        def _ensure_id(name: str) -> str:
            if name in ids:
                return ids[name]
            node_id = f"n{len(ids)}"
            while node_id in used_ids:
                node_id += "_"
            ids[name] = node_id
            used_ids.add(node_id)
            label = str(name).replace('"', "#quot;").replace("\n", " ")
            lines.append(f'    {node_id}["{label}"]')
            return node_id

        seen_edges: set[tuple[str, str]] = set()
        for source, target in self.edges:
            if (source, target) in seen_edges:
                continue
            seen_edges.add((source, target))
            lines.append(f"    {_ensure_id(source)} --> {_ensure_id(target)}")
        return "\n".join(lines) + "\n"
