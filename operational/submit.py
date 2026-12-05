"""Accounts, payloads, archive / state and the upload to the Energy Arena.

Accounts (API keys only from the git-ignored ``.env``):
    A  ARENA_API_KEY    -> lgb_long
    B  ARENA_API_KEY_2  -> eiser_plus

Every payload (live or dry run) is archived under
``data/live/payloads/<account>/<delivery day>/<cut-off>_<time>.json`` with its
metadata; ``data/live/state.json`` records what was sent per account, day and
cut-off (used to decide whether a failed model run can keep an earlier
submission for the same day).
"""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from dataclasses import dataclass

import pandas as pd

from _starter_core import _load_local_env_values, submit
from data_pipeline.config import DATA_ROOT, TIMEZONE

CHALLENGE_ID = "2"
API_BASE_DEFAULT = "https://api.energy-arena.org"
LIVE_DIR = DATA_ROOT / "live"
STATE = LIVE_DIR / "state.json"


@dataclass(frozen=True)
class Account:
    name: str
    env_key: str
    model: str


ACCOUNTS = (Account("A", "ARENA_API_KEY", "lgb_long"), Account("B", "ARENA_API_KEY_2", "eiser_plus"))


def api_key(account: Account) -> str:
    key = _load_local_env_values().get(account.env_key, "").strip()
    if not key:
        raise RuntimeError(f"{account.env_key} missing in .env")
    return key


def api_base() -> str:
    return (_load_local_env_values().get("ARENA_API_BASE_URL") or API_BASE_DEFAULT).strip()


def payload(day: pd.Timestamp, values: list[float]) -> dict:
    start = pd.Timestamp(day).tz_localize(TIMEZONE).isoformat()
    return {"challenge_id": CHALLENGE_ID, "target_start": start, "values": values}


@contextmanager
def _state():
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LIVE_DIR / ".state.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        yield state
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
        tmp.replace(STATE)


def earlier_submission(account: Account, day: pd.Timestamp, live: bool) -> dict | None:
    """Latest successful submission of ``account`` for ``day`` (any cut-off)."""
    ok = {"submitted"} if live else {"submitted", "dry_run"}
    with _state() as state:
        records = [r for r in state.get(account.name, {}).get(str(day.date()), {}).values() if r["status"] in ok]
    return max(records, key=lambda r: r["time"]) if records else None


def record(account: Account, day: pd.Timestamp, cutoff: str, entry: dict) -> None:
    with _state() as state:
        state.setdefault(account.name, {}).setdefault(str(day.date()), {})[cutoff] = entry


def send(account: Account, day: pd.Timestamp, cutoff: str, values: list[float], meta: dict,
         live: bool, log) -> bool:
    body = payload(day, values)
    now = pd.Timestamp.now(tz=TIMEZONE)
    folder = LIVE_DIR / "payloads" / account.name / str(day.date())
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{cutoff}_{now:%Y%m%dT%H%M%S}.json"
    if live:
        ok = submit(body, api_key(account), api_base(), dry_run=False, verbose=True)
        status = "submitted" if ok else "failed"
    else:
        ok, status = True, "dry_run"
    path.write_text(json.dumps({"payload": body, "meta": meta, "status": status,
                                "account": account.name, "time": now.isoformat()}, indent=1, default=str))
    record(account, day, cutoff, {"status": status, "time": now.isoformat(), "source": meta.get("source"),
                                  "file": str(path.relative_to(LIVE_DIR))})
    log(f"  [{account.name}] {day.date()} {cutoff}: {status} ({meta.get('source')}, "
        f"{len(values)} values, mean {sum(values) / len(values):.1f}) -> {path.name}")
    return ok
