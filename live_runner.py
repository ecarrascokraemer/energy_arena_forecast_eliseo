#!/usr/bin/env python3
"""Continuous operation: forecast and submit both models at every Arena cut-off.

Account A (ARENA_API_KEY) gets the long-history two-stage LightGBM, account B
(ARENA_API_KEY_2) the EiserPlus LEAR.  Slots (local time, see
``operational.schedule``): 07:00-11:00 for D+1, 12:00 for D+1 / D+2 / D+3 /
D+7.  Each job starts ``LEAD`` minutes early, updates the data, trains the
models (as of the cut-off - 15 min), and uploads before the cut-off.

Rules
* D-1 12:00: final forecast = mean(model, EXAA 10:15 price); without EXAA the
  model alone (run on the 11:00 information set).
* D-7 12:00: weekly naive (price profile of the same weekday one week before;
  no weather forecast reaches that far).
* stale inputs: newest available run / latest value (``operational.forecast``).
* model fails or misses its deadline: keep the earlier submission of the day
  if there is one, otherwise upload the naive profile of D-k.
* an upload that fails is retried (5 / 15 / 30 s); if a model forecast cannot
  be uploaded, the naive profile is tried once.

DRY RUN BY DEFAULT - nothing is sent unless ``--live`` is given.

    python live_runner.py plan                       # next slots and start times
    python live_runner.py job --slot "2026-12-06 07:00" [--live] [--no-update]
    python live_runner.py daemon [--live]            # endless loop (launchd)

Test switches for ``job``: ``--fail lgb_long`` (simulate a model crash),
``--drop-exaa`` (simulate missing EXAA), ``--no-update``, ``--replay`` (past
slot as a dry run without time limits - inputs remain as of the cut-off).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
UPDATE_SOURCES = ("exaa,exaa_history,icon_om,ecmwf,load,prices,generation,load_actual,"
                  "energy_charts,smard,balancing,commodities")
UPDATE_BUDGET = pd.Timedelta(minutes=12)


# ---------------------------------------------------------------------------
def _log_path() -> Path:
    (ROOT / "logs").mkdir(exist_ok=True)
    return ROOT / "logs" / f"live_{pd.Timestamp.now():%Y%m%d}.log"


def log(message: str) -> None:
    line = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    with open(_log_path(), "a") as fh:
        fh.write(line + "\n")


def notify(message: str) -> None:
    """macOS notification for fallbacks and failures (best effort)."""
    try:
        subprocess.run(["osascript", "-e", f'display notification "{message}" with title "Energy Arena"'],
                       timeout=5, capture_output=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
def update_data(deadline: pd.Timestamp) -> None:
    """Fetch the newest inputs; waits for a running 3-hourly update to finish."""
    from data_pipeline.config import TIMEZONE

    cmd = [PYTHON, "-W", "ignore", "-u", str(ROOT / "update_data.py"), "--sources", UPDATE_SOURCES,
           "--history-chunk", "0"]
    while True:
        remaining = (deadline - pd.Timestamp.now(tz=TIMEZONE)).total_seconds()
        if remaining < 30:
            log("data update: no time left - using the stored data")
            return
        try:
            out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            log("data update: timed out - using the stored data")
            return
        with open(ROOT / "logs" / f"live_update_{pd.Timestamp.now():%Y%m%d}.log", "a") as fh:
            fh.write(out.stdout + out.stderr)
        if "still running - skipping" in out.stdout:
            log("data update: another update is running, waiting 30 s")
            time.sleep(30)
            continue
        log(f"data update finished (exit {out.returncode})")
        return


def _worker(queue, model: str, k: int, hour: int, day: str, fail: bool) -> None:
    try:
        from modeling.cutoffs import Cutoff
        from operational.forecast import model_forecast

        if fail:
            raise RuntimeError("simulated model failure (--fail)")
        pred, info = model_forecast(model, Cutoff(k, hour), pd.Timestamp(day))
        try:                       # stop idle joblib workers (they would linger ~5 min)
            from joblib.externals.loky import get_reusable_executor
            get_reusable_executor().shutdown(wait=True)
        except Exception:
            pass
        queue.put(("ok", pred, info))
    except Exception as exc:
        queue.put(("error", f"{type(exc).__name__}: {exc}", traceback.format_exc()))


def compute(model: str, cutoff, day: pd.Timestamp, deadline: pd.Timestamp, fail: bool):
    """Run one model forecast in a child process; raises on error / timeout."""
    from data_pipeline.config import TIMEZONE

    timeout = (deadline - pd.Timestamp.now(tz=TIMEZONE)).total_seconds()
    if timeout < 20:
        raise TimeoutError("no time left before the model deadline")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(queue, model, cutoff.days_ahead, cutoff.hour, str(day.date()), fail))
    began = time.time()
    proc.start()
    try:
        result = queue.get(timeout=timeout)
    except Exception:
        proc.terminate()
        raise TimeoutError(f"{model} did not finish within {timeout:.0f} s")
    proc.join(5)
    if proc.is_alive():            # idle joblib / loky workers keep the child alive
        proc.terminate()
        proc.join(5)
    if result[0] != "ok":
        log(result[2].strip().splitlines()[-1] if len(result) > 2 else "")
        raise RuntimeError(result[1])
    _, pred, info = result
    info["seconds"] = round(time.time() - began, 1)
    return pred, info


# ---------------------------------------------------------------------------
def run_target(slot, target, account, live: bool, fail: set, drop_exaa: bool, deadline) -> None:
    from modeling.cutoffs import Cutoff
    from operational import forecast as fc
    from operational import submit as sb

    day, cutoff, k = target.day, target.cutoff, target.cutoff.days_ahead
    meta = {"slot": slot.key, "cutoff": cutoff.name, "account": account.name, "model": account.model}
    try:
        if k == 7:
            pred, info = fc.naive(day, 7)
            meta.update(info, source="naive_weekly")
        else:
            model_cutoff, ex = cutoff, None
            if cutoff.name == "D-1_1200":
                ex = None if drop_exaa else fc.exaa(day)
                if ex is None:
                    model_cutoff = Cutoff(1, 11)
                    log(f"  [{account.name}] EXAA for {day.date()} missing -> model alone (11:00 information set)")
                    notify(f"EXAA fehlt fuer {day.date()} - Modell ohne EXAA")
            pred, info = compute(account.model, model_cutoff, day, deadline, account.model in fail)
            meta.update(info)
            if ex is not None:
                pred = 0.5 * (pred + ex.reindex(pred.index))
                meta.update(source="model+exaa", exaa_mean=round(float(ex.mean()), 2))
            else:
                meta.update(source="model")
            if info.get("filled_with_latest"):
                log(f"  [{account.name}] stale inputs replaced by latest value: {info['filled_with_latest']}")
        values = fc.finalize(pred, day)
    except Exception as exc:
        log(f"  [{account.name}] {day.date()} {cutoff.name}: forecast failed - {type(exc).__name__}: {exc}")
        prior = sb.earlier_submission(account, day, live)
        if prior is not None:
            log(f"  [{account.name}] keeping the earlier submission for {day.date()} ({prior['file']})")
            notify(f"{account.name}: Modell fehlgeschlagen, fruehere Abgabe bleibt ({day.date()})")
            sb.record(account, day, cutoff.name, {"status": "kept_earlier", "time": pd.Timestamp.now().isoformat(),
                                                  "source": prior["file"], "file": prior["file"]})
            return
        pred, info = fc.naive(day, k)
        meta.update(info, source="naive_fallback", error=str(exc))
        values = fc.finalize(pred, day)
        notify(f"{account.name}: naiver Fallback fuer {day.date()} {cutoff.name}")
    ok = sb.send(account, day, cutoff.name, values, meta, live, log)
    if not ok and meta.get("source") != "naive_fallback":
        log(f"  [{account.name}] upload failed - trying the naive profile once")
        pred, info = fc.naive(day, k)
        meta.update(info, source="naive_after_upload_error")
        ok = sb.send(account, day, cutoff.name, fc.finalize(pred, day), meta, live, log)
    if not ok:
        notify(f"{account.name}: Abgabe fehlgeschlagen {day.date()} {cutoff.name}")


def run_job(slot, live: bool, update: bool = True, fail: set = frozenset(), drop_exaa: bool = False,
            replay: bool = False) -> None:
    from data_pipeline.config import TIMEZONE
    from operational.submit import ACCOUNTS

    began = time.time()
    log(f"=== slot {slot.key} ({'LIVE' if live else 'DRY RUN'}), targets "
        + ", ".join(t.key for t in slot.targets))
    now = pd.Timestamp.now(tz=TIMEZONE)
    deadline = slot.model_deadline
    if replay:                      # test of a past slot: inputs stay as of the cut-off, no time limit
        assert not live, "--replay is for dry runs only"
        deadline, update = now + pd.Timedelta(minutes=30), False
    if update and now < slot.model_deadline - pd.Timedelta(minutes=8):
        update_data(min(now + UPDATE_BUDGET, slot.model_deadline - pd.Timedelta(minutes=8)))
    for target in slot.targets:                       # D-1 first, then D-2, D-3, D-7
        for account in ACCOUNTS:
            try:
                run_target(slot, target, account, live, fail, drop_exaa, deadline)
            except Exception as exc:                  # never let one target stop the others
                log(f"  [{account.name}] {target.key}: unexpected error {type(exc).__name__}: {exc}")
                notify(f"{account.name}: Fehler {target.key}")
    log(f"=== slot {slot.key} done in {time.time() - began:.0f} s "
        f"(submit deadline {slot.submit_deadline:%H:%M}, now {pd.Timestamp.now(tz=TIMEZONE):%H:%M:%S})")


# ---------------------------------------------------------------------------
def daemon(live: bool) -> None:
    from data_pipeline.config import DATA_ROOT, TIMEZONE
    from operational.schedule import upcoming

    state_path = DATA_ROOT / "live" / "daemon_slots.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(state_path.read_text()) if state_path.exists() else {}
    log(f"daemon started ({'LIVE' if live else 'DRY RUN'})")
    while True:
        now = pd.Timestamp.now(tz=TIMEZONE)
        slot = next(s for s in upcoming(now) if s.key not in done)
        (DATA_ROOT / "live" / "heartbeat.txt").write_text(
            f"{now.isoformat()} next slot {slot.key}, job starts {slot.start:%Y-%m-%d %H:%M}\n")
        if now >= slot.start:
            if now < slot.submit_deadline - pd.Timedelta(minutes=1):
                cmd = [PYTHON, "-W", "ignore", "-u", str(ROOT / "live_runner.py"), "job", "--slot",
                       slot.time.isoformat()] + (["--live"] if live else [])
                try:
                    subprocess.run(cmd, cwd=ROOT, timeout=(slot.time - now).total_seconds() + 60)
                    done[slot.key] = "run"
                except subprocess.TimeoutExpired:
                    log(f"slot {slot.key}: job killed at the cut-off")
                    done[slot.key] = "timeout"
            else:
                log(f"slot {slot.key}: missed (computer asleep / daemon not running?)")
                notify(f"Slot {slot.key} verpasst")
                done[slot.key] = "missed"
            keep = sorted(done)[-60:]
            state_path.write_text(json.dumps({k: done[k] for k in keep}, indent=1))
            continue
        time.sleep(min(30.0, max(1.0, (slot.start - now).total_seconds())))


def plan(now_text: str | None) -> None:
    from data_pipeline.config import TIMEZONE
    from operational.schedule import upcoming

    now = pd.Timestamp(now_text, tz=TIMEZONE) if now_text else pd.Timestamp.now(tz=TIMEZONE)
    print(f"now {now:%Y-%m-%d %H:%M %Z}")
    for slot in upcoming(now, days=1)[:8]:
        print(f"  slot {slot.time:%a %d.%m %H:%M}  job {slot.start:%H:%M}  model deadline "
              f"{slot.model_deadline:%H:%M}  targets: " + ", ".join(t.key for t in slot.targets))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_job = sub.add_parser("job")
    p_job.add_argument("--slot", required=True)
    p_job.add_argument("--live", action="store_true")
    p_job.add_argument("--no-update", action="store_true")
    p_job.add_argument("--fail", default="", help="comma-separated models to fail (test)")
    p_job.add_argument("--drop-exaa", action="store_true", help="simulate missing EXAA (test)")
    p_job.add_argument("--replay", action="store_true", help="past slot, dry run without deadlines (test)")
    p_daemon = sub.add_parser("daemon")
    p_daemon.add_argument("--live", action="store_true")
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--now")
    args = parser.parse_args()
    if args.cmd == "job":
        from operational.schedule import slot_at

        run_job(slot_at(args.slot), args.live, update=not args.no_update,
                fail=set(filter(None, args.fail.split(","))), drop_exaa=args.drop_exaa,
                replay=args.replay)
    elif args.cmd == "daemon":
        daemon(args.live)
    else:
        plan(args.now)


if __name__ == "__main__":
    main()
