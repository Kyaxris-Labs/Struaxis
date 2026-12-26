"""Declarative type markers for node inputs and outputs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TypeKind(StrEnum):
    FILE = "file"
    JSON = "json"
    VALUE = "value"
    ARTIFACT = "artifact"
    TEXT = "text"


@dataclass(frozen=True)
class TypeMarker:
    """Identity marker describing how a node input/output is normalized."""

    kind: TypeKind

    def __repr__(self) -> str:
        return self.kind.value.capitalize()


File = TypeMarker(TypeKind.FILE)
JSON = TypeMarker(TypeKind.JSON)
Value = TypeMarker(TypeKind.VALUE)
Artifact = TypeMarker(TypeKind.ARTIFACT)
Text = TypeMarker(TypeKind.TEXT)
