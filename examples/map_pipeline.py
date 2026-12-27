"""Map/fan-out pipeline with a per-item cache.

Run from the repository root with no API keys or optional extras:

    python examples/map_pipeline.py

The first two runs use the same input list, so the second run hits the
whole-node cache. The third run changes one record and reuses the two
unchanged items from ``<home>/map_cache``. The last run changes a config
key, so all three items run again.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from struaxis import JSON, Engine, Pipeline, map_node


@map_node(
    name="normalize",
    inputs={"records": JSON},
    outputs={"normalized": JSON},
    items_input="records",
    results_output="normalized",
    config_keys=["prefix"],
    max_concurrency=3,
    retries=1,
)
def normalize(ctx, record, config):
    text = " ".join(str(record["text"]).split())
    return {"id": record["id"], "label": f"{config['prefix']}:{text.lower()}"}


def build_pipeline(prefix: str = "doc") -> Pipeline:
    return Pipeline(
        name="map-example",
        nodes=[normalize],
        inputs={"records": JSON},
        bindings={"normalize.records": "records"},
        config={"prefix": prefix},
    )


def _output(engine: Engine, result) -> list[dict[str, str]]:
    ref = result.outputs["normalize"]["normalized"]
    return json.loads(engine.artifacts.read_bytes(ref, workspace=engine.workspace))


def _map_stats(engine: Engine, run_id: str) -> dict[str, int]:
    events = engine.ledger.list_events(run_id, limit=None)
    event = next(e for e in events if e["event_type"] == "node_map_stats")
    return event["data"]


def main() -> None:
    first_records = [
        {"id": "a", "text": "  First   record "},
        {"id": "b", "text": "Second record"},
        {"id": "c", "text": "Third record"},
    ]
    changed_records = [
        first_records[0],
        first_records[1],
        {"id": "d", "text": "Fourth record"},
    ]
    with tempfile.TemporaryDirectory(prefix="struaxis-map-") as tmp:
        root = Path(tmp)
        with Engine(home=root / ".struaxis", workspace=root) as engine:
            first = engine.run(build_pipeline(), inputs={"records": first_records})
            repeat = engine.run(build_pipeline(), inputs={"records": first_records})
            changed = engine.run(build_pipeline(), inputs={"records": changed_records})
            prefixed = engine.run(
                build_pipeline("note"), inputs={"records": changed_records}
            )

            assert first.status == "succeeded", first.errors
            assert repeat.status == "succeeded", repeat.errors
            assert changed.status == "succeeded", changed.errors
            assert prefixed.status == "succeeded", prefixed.errors
            assert repeat.cached_nodes == ["normalize"]
            assert changed.cached_nodes == []
            assert _map_stats(engine, changed.run_id)["cached_items"] == 2
            assert _map_stats(engine, changed.run_id)["executed_items"] == 1
            assert _map_stats(engine, prefixed.run_id)["executed_items"] == 3

            summary = {
                "first": {
                    "status": first.status,
                    "cached_nodes": first.cached_nodes,
                    "map": _map_stats(engine, first.run_id),
                    "output": _output(engine, first),
                },
                "repeat": {
                    "status": repeat.status,
                    "cached_nodes": repeat.cached_nodes,
                },
                "changed": {
                    "status": changed.status,
                    "map": _map_stats(engine, changed.run_id),
                    "output": _output(engine, changed),
                },
                "prefixed": {
                    "status": prefixed.status,
                    "map": _map_stats(engine, prefixed.run_id),
                    "output": _output(engine, prefixed),
                },
            }
            print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
