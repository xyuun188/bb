#!/usr/bin/env python3
"""Collect one complete system-audit snapshot in an isolated process."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.runtime_env_bootstrap import (  # noqa: E402
    drop_privileges_to_runtime_user_if_needed,
    load_runtime_env_files,
)

load_runtime_env_files(project_root=ROOT)
drop_privileges_to_runtime_user_if_needed(project_root=ROOT)
if os.name != "nt":
    try:
        nice_value = int(os.environ.get("BB_SYSTEM_AUDIT_NICE", "0") or 0)
        if nice_value:
            os.nice(nice_value)
    except (OSError, ValueError):
        pass

from core.safe_output import safe_error_text  # noqa: E402
from db.session import close_db  # noqa: E402
from services.secure_runtime_config import load_secure_settings_into_runtime  # noqa: E402
from web_dashboard.api.system_audit import (  # noqa: E402
    SYSTEM_AUDIT_RUNNER_RESULT_PREFIX,
    collect_system_audit_status,
)


async def run_once(
    *,
    record_history: bool,
    source: str,
    fresh_required_audits: bool = True,
    collector: Callable[..., Awaitable[dict[str, Any]]] = collect_system_audit_status,
) -> dict[str, Any]:
    try:
        await load_secure_settings_into_runtime()
        payload = await collector(
            record_history=record_history,
            source=source,
            fresh_required_audits=fresh_required_audits,
        )
        return {
            "ok": True,
            "checked_at": payload.get("checked_at"),
            "status": payload.get("status"),
        }
    finally:
        from web_dashboard.api.dashboard import shutdown_dashboard_read_clients

        try:
            await shutdown_dashboard_read_clients()
        finally:
            await close_db()


async def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="subprocess")
    parser.add_argument("--no-record-history", action="store_true")
    parser.add_argument(
        "--fresh-required-audits",
        action="store_true",
        help="Bypass recent required-card snapshots for an operator-requested full scan.",
    )
    args = parser.parse_args()
    try:
        result = await run_once(
            record_history=not bool(args.no_record_history),
            source=str(args.source or "subprocess")[:80],
            fresh_required_audits=bool(args.fresh_required_audits),
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        result = {
            "ok": False,
            "error": safe_error_text(exc, limit=500),
        }
        exit_code = 1
    else:
        exit_code = 0
    print(
        SYSTEM_AUDIT_RUNNER_RESULT_PREFIX + json.dumps(result, ensure_ascii=False, sort_keys=True)
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
