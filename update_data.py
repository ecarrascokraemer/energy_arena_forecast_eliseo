#!/usr/bin/env python3
"""Build and update the local input-data store (``data/``).

Examples
--------
Regular update (the scheduler runs this every 3 h):
    python update_data.py
    -> new ICON-D2 runs (DWD, 00/03/06/09Z), MOSMIX_S issues, recent ECMWF and
       ICON (Open-Meteo) runs, ENTSO-E load forecast + prices, TTF/EUA, plus a
       chunk of the Open-Meteo history backlog (--history-chunk runs).

Large history download in one go (stops cleanly at the daily API limit):
    python update_data.py --sources icon_om,ecmwf --backfill

Coverage overview:
    python update_data.py --status

Nothing here submits anything to the Energy Arena.
"""

from __future__ import annotations

import argparse
import signal
import sys
import traceback
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from data_pipeline.locks import hold_nonblocking
from data_pipeline import backup_sources, balancing, commodities, entsoe_data, exaa, icon_d2, mosmix, openmeteo_prevday, openmeteo_runs
from data_pipeline.config import DATA_ROOT, icon_dir, mosmix_dir

HAS_ALARM = hasattr(signal, "SIGALRM")
ENTSOE_KINDS = ("load", "prices", "res_forecast", "generation", "load_actual")
ALL_SOURCES = ("exaa", "exaa_history", "icon", "icon_om", "ecmwf", "icon_om_hub", "ecmwf_hub", "icon_prevday", "mosmix", *ENTSOE_KINDS, "energy_charts", "smard", "balancing", "commodities")
OPENMETEO_PRIORITY = ("icon_om", "ecmwf", "icon_om_hub", "ecmwf_hub")   # one backlog queue


SOURCE_TIME_LIMIT = 25 * 60     # seconds per source (live data)


class SourceTimeout(RuntimeError):
    pass


def _alarm(signum, frame):
    raise SourceTimeout("time limit exceeded (hanging connection?)")


def _run(name: str, func, *args, time_limit: int | None = SOURCE_TIME_LIMIT, **kwargs):
    """Run one source; a hanging download is aborted after ``time_limit`` so the
    lock is released and the next scheduled call can run."""
    print(f"\n=== {name} ===", flush=True)
    if HAS_ALARM:     # Windows has no SIGALRM: rely on the HTTP timeouts there
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(time_limit or 0)
    try:
        result = func(*args, **kwargs)
        if isinstance(result, list):
            print(f"  new: {len(result)}" + (f" ({result[0]} .. {result[-1]})" if result else ""), flush=True)
        return True, result
    except Exception:  # keep the other sources running
        traceback.print_exc()
        return False, None
    finally:
        if HAS_ALARM:
            signal.alarm(0)


def status() -> None:
    def describe(path: Path, key: str, mask=None) -> str:
        if not path.is_file():
            return "-"
        frame = pd.read_parquet(path)
        if mask is not None:
            frame = frame[mask(frame)]
        if frame.empty:
            return "-"
        values = frame[key]
        first, last = values.min(), values.max()
        if isinstance(first, pd.Timestamp):
            first, last = f"{first:%Y-%m-%d %H:%M}", f"{last:%Y-%m-%d %H:%M}"
        return f"{first} .. {last}  ({values.nunique()} unique)"

    print("Data store coverage")
    for hour in icon_d2.RUN_HOURS:
        print(f"  {'ICON-D2 DWD ' + hour + 'Z (delivery)':34s} "
              f"{describe(icon_dir(5) / 'u10.parquet', 'delivery_date', lambda f, h=hour: f['run_hour'] == h)}")
    for model, label in (("icon_om", "ICON-D2 Open-Meteo"), ("ecmwf", "ECMWF IFS Open-Meteo")):
        spec = openmeteo_runs.MODELS[model]
        path = spec.directory(5) / "u10.parquet"
        for hour in spec.run_hours:
            print(f"  {label + f' {hour:02d}Z (issue)':34s} "
                  f"{describe(path, 'issue_time', lambda f, h=hour: f['issue_time'].dt.hour == h)}")
        print(f"    backlog: {openmeteo_runs.backlog(model)} runs missing since {spec.history_start}")
        hub = openmeteo_runs.MODELS[f"{model}_hub"]
        print(f"  {label + ' hub ' + hub.key_field[1:] + ' m':34s} "
              f"{describe(hub.directory(5) / f'{hub.key_field}.parquet', 'issue_time')}   "
              f"(backlog {openmeteo_runs.backlog(f'{model}_hub')} runs, "
              f"{'/'.join(f'{h:02d}' for h in hub.run_hours)}Z)")
    print(f"  {'ICON-D2 previous_day1 (valid time)':34s} "
          f"{describe(openmeteo_prevday.directory(5) / 'u10.parquet', 'timestamp')}")
    print(f"  {'MOSMIX_S (issue)':34s} {describe(mosmix_dir(5) / 'u10.parquet', 'issue_time')}")
    for kind, label in (("load", "ENTSO-E load forecast DA"), ("load_actual", "ENTSO-E load actual"),
                        ("prices", "ENTSO-E prices DA"), ("res_forecast", "ENTSO-E wind/solar forecast DA"),
                        ("generation", "ENTSO-E generation actual")):
        print(f"  {label:34s} {describe(entsoe_data.path_for(kind), 'timestamp')}")
    print(f"  {'Energy-Charts prices DA':34s} {describe(backup_sources.EC_PATH, 'timestamp')}")
    print(f"  {'SMARD forecasts/actuals':34s} {describe(backup_sources.SMARD_PATH, 'timestamp')}")
    print(f"  {'Regelleistung capacity (day)':34s} {describe(balancing.CAPACITY_PATH, 'date')}")
    print(f"  {'Regelleistung energy (day)':34s} {describe(balancing.ENERGY_PATH, 'date')}")
    print(f"  {'TTF / EUA (date)':34s} {describe(commodities.PATH, 'date')}")
    print(f"  {'EXAA 10:15 DE (delivery day)':34s} "
          f"{describe(exaa.PATH, 'date', lambda f: (f['auction'] == 'grey') & (f['market'] == 'DE'))}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", default=",".join(ALL_SOURCES),
                        help=f"comma list out of {','.join(ALL_SOURCES)}")
    parser.add_argument("--exclude", default="",
                        help="comma list of sources to skip (e.g. icon on Windows without cfgrib)")
    parser.add_argument("--backfill", action="store_true",
                        help="full history: Open-Meteo until the API limit, ENTSO-E from 2023, Yahoo max")
    parser.add_argument("--history-chunk", type=int, default=45,
                        help="Open-Meteo backlog runs fetched per regular call (default 45, ~14 min; "
                             "8 calls/day stay below the 10,000 calls/day API limit)")
    parser.add_argument("--start", type=date.fromisoformat, help="override history start date")
    parser.add_argument("--import-eiser", type=Path, metavar="EISER_REPO",
                        help="copy Eiser's ICON-D2 history (data/icon/c*) and exit")
    parser.add_argument("--status", action="store_true", help="print data coverage and exit")
    args = parser.parse_args(argv)

    if args.status:
        status()
        return 0
    if args.import_eiser:
        icon_d2.import_eiser_history(args.import_eiser)
        status()
        return 0

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    excluded = {s.strip() for s in args.exclude.split(",") if s.strip()}
    sources = [s for s in sources if s not in excluded]
    unknown = (set(sources) | excluded) - set(ALL_SOURCES)
    if unknown:
        parser.error(f"unknown sources: {sorted(unknown)}")

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    # an EXAA-only call (scheduled shortly after the 10:15 auction) must not be
    # blocked by a long full run; exaa.update() serialises its own writes
    lock = hold_nonblocking(DATA_ROOT / (".exaa_only.lock" if sources == ["exaa"] else ".update.lock"))
    if lock is None:
        print("another update_data.py is still running - skipping this call")
        return 0
    print(f"update_data.py started {datetime.now():%Y-%m-%d %H:%M:%S}", flush=True)

    ok = True
    # 1) time-critical live data first
    if "exaa" in sources:
        ok &= _run("EXAA 10:15 auction (exaa.at, newest 2 delivery days)", exaa.update, time_limit=5 * 60)[0]
    if "exaa_history" in sources:
        start = pd.Timestamp(args.start) if args.start else (exaa.HISTORY_START if args.backfill else None)
        ok &= _run("EXAA 10:15 history (ENTSO-E sequence 2)", exaa.update_history, start)[0]
    if "icon" in sources:
        ok &= _run("ICON-D2 DWD grid (00/03/06/09Z)", icon_d2.update)[0]
    if "mosmix" in sources:
        ok &= _run("MOSMIX_S", mosmix.update)[0]
    for model in ("icon_om", "ecmwf"):       # new runs come with all fields incl. hub height
        if model in sources:
            ok &= _run(f"{model}: recent runs", openmeteo_runs.update, model)[0]
    for kind in ENTSOE_KINDS:
        if kind in sources:
            start = args.start or (entsoe_data.HISTORY_START if args.backfill else None)
            ok &= _run(f"ENTSO-E {kind}", entsoe_data.update, kind, start=start)[0]
    if "energy_charts" in sources:
        start = args.start or (backup_sources.HISTORY_START if args.backfill else None)
        ok &= _run("Energy-Charts price", backup_sources.update_energy_charts, start=start)[0]
    if "smard" in sources:
        start = args.start or (backup_sources.HISTORY_START if args.backfill else None)
        ok &= _run("SMARD", backup_sources.update_smard, start=start)[0]
    if "balancing" in sources:
        start = args.start or (balancing.HISTORY_START if args.backfill else None)
        ok &= _run("Regelleistung (regelleistung.net)", balancing.update, start=start,
                   time_limit=None if args.backfill else SOURCE_TIME_LIMIT)[0]
    if "commodities" in sources:
        ok &= _run("TTF / EUA", commodities.update, full=args.backfill)[0]
    if "icon_prevday" in sources:
        start = args.start or (openmeteo_prevday.HISTORY_START if args.backfill else None)
        ok &= _run("ICON-D2 previous_day1 (Open-Meteo Previous Runs, history proxy)",
                   openmeteo_prevday.update, start=start)[0]

    # 2) Open-Meteo history backlog: one queue over both models, newest runs
    #    first (shared API budget), so recent gaps close before old history
    models = [m for m in OPENMETEO_PRIORITY if m in sources]
    budget = None if args.backfill else args.history_chunk
    if models and budget != 0:
        # 45 runs x 18.5 s ~ 14 min; a full --backfill may run for hours
        limit = None if budget is None else int(budget * 40)
        ok &= _run("Open-Meteo history backlog (newest first)", openmeteo_runs.update_many, models,
                   start=args.start or date(2000, 1, 1), max_runs=budget, time_limit=limit)[0]

    print()
    status()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
