"""Vast.ai credit check and budget-guarded instance lifecycle example.

Requires ``VAST_API_KEY`` in the environment. Examples:

    python examples/vast_lifecycle.py
    python examples/vast_lifecycle.py --start 12345678
    python examples/vast_lifecycle.py --stop 12345678
"""

from __future__ import annotations

import argparse
import json

from struaxis.adapters.vast import (
    BudgetPolicy,
    VastClient,
    VastConfigError,
    VastCreditGuard,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, metavar="INSTANCE_ID")
    parser.add_argument("--stop", type=int, metavar="INSTANCE_ID")
    parser.add_argument("--min-credit", type=float, default=5.0)
    parser.add_argument("--max-hourly", type=float, default=2.0)
    parser.add_argument("--max-runtime-hours", type=float, default=6.0)
    parser.add_argument("--max-total", type=float, default=None)
    args = parser.parse_args()

    client = VastClient()
    policy = BudgetPolicy(
        min_credit_usd=args.min_credit,
        max_hourly_usd=args.max_hourly,
        max_runtime_hours=args.max_runtime_hours,
        max_total_usd=args.max_total,
    )
    guard = VastCreditGuard(client, policy)
    try:
        account = client.account()
        print(json.dumps({"credit_usd": account.credit, "balance": account.balance}))
        if args.start is not None:
            decision = guard.safe_start(args.start)
            print(
                json.dumps(
                    {
                        "action": "start",
                        "instance_id": args.start,
                        "allowed": decision.allowed,
                        "reasons": list(decision.reasons),
                    }
                )
            )
            return 0 if decision.allowed else 1
        if args.stop is not None:
            guard.safe_stop(args.stop)
            print(json.dumps({"action": "stop", "instance_id": args.stop}))
            return 0
        instances = [
            {
                "id": inst.id,
                "status": inst.status,
                "gpu": inst.gpu_name,
                "hourly_cost": inst.hourly_cost,
                "ssh_host": inst.ssh_host,
                "ssh_port": inst.ssh_port,
            }
            for inst in client.list_instances()
        ]
        print(json.dumps({"instances": instances}, indent=2))
        return 0
    except VastConfigError as exc:
        print(f"Configuration error: {exc}")
        return 2
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
