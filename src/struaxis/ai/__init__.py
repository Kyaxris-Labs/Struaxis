"""Generic AI workflow presets built from the core node/gate/adapter APIs."""

from __future__ import annotations

from struaxis.ai.nodes import (
    make_command_node,
    make_dedup_gate_node,
    make_hash_lock_gate_node,
    make_overlap_gate_node,
    make_pii_gate_node,
    make_schema_gate_node,
    make_teacher_batch_node,
)

__all__ = [
    "make_command_node",
    "make_dedup_gate_node",
    "make_hash_lock_gate_node",
    "make_overlap_gate_node",
    "make_pii_gate_node",
    "make_schema_gate_node",
    "make_teacher_batch_node",
]
