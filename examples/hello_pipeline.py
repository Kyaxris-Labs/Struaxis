"""Minimal cached two-node pipeline.

Run from the repository root:

    python examples/hello_pipeline.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from struaxis import JSON, Engine, Pipeline, Value, node


@node(name="double", inputs={"n": Value}, outputs={"out": JSON})
def double(ctx, inputs, config):
    return {"out": {"value": inputs["n"] * 2}}


@node(name="label", inputs={"data": JSON}, outputs={"text": JSON}, config_keys=["label"])
def label(ctx, inputs, config):
    payload = json.loads(ctx.artifacts.read_bytes(inputs["data"]))
    return {"text": {"label": config["label"], "value": payload["value"]}}


def build_pipeline(label_text: str = "example") -> Pipeline:
    return Pipeline(
        name="hello",
        nodes=[double, label],
        inputs={"n": Value},
        bindings={"double.n": "n", "label.data": "double.out"},
        config={"label": label_text},
    )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="struaxis-hello-") as tmp:
        root = Path(tmp)
        with Engine(home=root / ".struaxis", workspace=root) as engine:
            first = engine.run(build_pipeline(), inputs={"n": 21})
            second = engine.run(build_pipeline(), inputs={"n": 21})
            print(
                json.dumps(
                    {
                        "first_status": first.status,
                        "first_cached": first.cached_nodes,
                        "second_status": second.status,
                        "second_cached": second.cached_nodes,
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
