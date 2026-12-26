"""Module entry point for ``python -m struaxis._worker``."""

from __future__ import annotations

import json
import sys

from struaxis.runtime.worker import run_worker


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read())
    except (json.JSONDecodeError, OSError) as exc:
        print(f"invalid worker payload: {exc}", file=sys.stderr)
        return 2
    if not isinstance(payload, dict):
        print("invalid worker payload: expected object", file=sys.stderr)
        return 2
    return run_worker(payload)


if __name__ == "__main__":
    raise SystemExit(main())
