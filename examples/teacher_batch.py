"""Batched OpenAI-compatible teacher call through a Struaxis preset node.

Set ``OPENAI_API_KEY`` (or ``STRUAXIS_TEACHER_API_KEY``) to make a live call;
otherwise the example prints a dry-run notice. The key is read from the named
environment variable and is never placed in config, logs or artifacts.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from struaxis import Engine, Pipeline, Value
from struaxis.ai.nodes import make_teacher_batch_node


def main() -> None:
    api_key_env = "OPENAI_API_KEY"
    if not os.environ.get(api_key_env):
        print("Set OPENAI_API_KEY to run this live teacher example.")
        return
    teacher_node = make_teacher_batch_node(name="teach")
    pipeline = Pipeline(
        name="teacher-batch-example",
        nodes=[teacher_node],
        inputs={"requests": Value},
        bindings={"teach.requests": "requests"},
        config={
            "teacher": {
                "model": os.environ.get("STRUAXIS_TEACHER_MODEL", "gpt-4o-mini"),
                "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                "api_key_env": api_key_env,
                "concurrency": 2,
                "max_retries": 2,
            }
        },
    )
    requests = [
        {
            "request_id": "one",
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "params": {"temperature": 0.0, "max_tokens": 16},
        }
    ]
    with tempfile.TemporaryDirectory(prefix="struaxis-teacher-") as tmp:
        root = Path(tmp)
        with Engine(home=root / ".struaxis", workspace=root) as engine:
            result = engine.run(pipeline, inputs={"requests": requests})
            if not result.ok:
                print("run failed:", result.errors)
                return
            responses_ref = result.outputs["teach"]["responses"]
            usage_ref = result.outputs["teach"]["usage"]
            for label, ref in (("responses", responses_ref), ("usage", usage_ref)):
                print(label + ":", engine.artifacts.read_bytes(ref).decode("utf-8"))


if __name__ == "__main__":
    main()
