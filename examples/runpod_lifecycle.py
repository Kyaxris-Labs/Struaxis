"""Runpod v2 balance check and budget-guarded pod lifecycle example.

Requires ``RUNPOD_API_KEY`` in the environment. Examples:

    python examples/runpod_lifecycle.py
    python examples/runpod_lifecycle.py --start pod_abc123
    python examples/runpod_lifecycle.py --stop pod_abc123
    python examples/runpod_lifecycle.py --terminate pod_abc123
"""

from __future__ import annotations

import argparse
import json

from struaxis.adapters.runpod import (
    RunpodBalanceGuard,
    RunpodClient,
    RunpodConfigError,
    RunpodGuardPolicy,
)


def _public_billing_mode(value: object) -> str | None:
    """Return an allowlisted billing mode label for display."""

    normalized = value.strip().upper() if isinstance(value, str) else ""
    if normalized == "PREPAID":
        return "PREPAID"
    if normalized == "POSTPAID":
        return "POSTPAID"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", metavar="POD_ID")
    parser.add_argument("--stop", metavar="POD_ID")
    parser.add_argument("--terminate", metavar="POD_ID")
    parser.add_argument("--min-balance", type=float, default=5.0)
    parser.add_argument("--max-hourly", type=float, default=2.0)
    parser.add_argument("--max-runtime-hours", type=float, default=6.0)
    parser.add_argument("--max-total", type=float, default=None)
    parser.add_argument(
        "--require-postpaid-balance",
        action="store_true",
        help="Apply the minimum balance check to POSTPAID accounts too.",
    )
    args = parser.parse_args()

    client = RunpodClient()
    policy = RunpodGuardPolicy(
        min_balance_usd=args.min_balance,
        max_hourly_usd=args.max_hourly,
        max_runtime_hours=args.max_runtime_hours,
        max_total_usd=args.max_total,
        require_balance_when_postpaid=args.require_postpaid_balance,
    )
    guard = RunpodBalanceGuard(client, policy)
    try:
        account = client.account()
        print(
            json.dumps(
                {
                    "balance_usd": account.balance,
                    "billing_mode": _public_billing_mode(account.billing_mode),
                }
            )
        )
        if args.start is not None:
            decision = guard.safe_start(args.start)
            print(
                json.dumps(
                    {
                        "action": "start",
                        "pod_id": args.start,
                        "allowed": decision.allowed,
                        "reasons": list(decision.reasons),
                        "hourly_cost_usd": decision.hourly_cost_usd,
                        "estimated_max_cost_usd": decision.estimated_max_cost_usd,
                    }
                )
            )
            return 0 if decision.allowed else 1
        if args.stop is not None:
            guard.safe_stop(args.stop)
            print(json.dumps({"action": "stop", "pod_id": args.stop}))
            return 0
        if args.terminate is not None:
            client.terminate_pod(args.terminate)
            print(json.dumps({"action": "terminate", "pod_id": args.terminate}))
            return 0
        pods = [
            {
                "id": pod.id,
                "name": pod.name,
                "status": pod.status,
                "hourly_cost": pod.hourly_cost,
                "data_center_id": pod.data_center_id,
                "ssh_host": pod.ssh_host,
                "ssh_port": pod.ssh_port,
            }
            for pod in client.list_pods()
        ]
        print(json.dumps({"pods": pods}, indent=2))
        return 0
    except RunpodConfigError as exc:
        print(f"Configuration error: {exc}")
        return 2
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
