"""As-of feature table for one cut-off (no look-ahead).

One row per delivery quarter hour of day D (UTC timestamp, local MTU 0..95).
For every row only information published before the cut-off is used:

weather    newest ICON-D2 run (Open-Meteo, D-1 cut-offs only) and newest ECMWF
           IFS 00Z run available at the cut-off, Eiser's clusters: wind speed
           sqrt(u^2+v^2) per cluster (hourly -> 15 min linear), direct and
           diffuse shortwave radiation per cluster (hourly mean -> its 4 QH),
           plus area means (wind, wind^3, radiation) and daily means.
           D-2 / D-3 use ECMWF only.  Missing ICON -> ECMWF values.
prices     day D-k (newest known day), D-k-1 and D-7: same MTU, full 96-MTU
           vectors (LEAR, as Eiser) and daily mean / min / max / std; mean and
           std of the same MTU over the 7 newest known days.
load       ENTSO-E day-ahead load forecast for D at D-1 11:00 / 12:00 (published
           <= 10:00); otherwise actual load of D-7 (always known).
hub wind   wind speed at hub height per cluster (``hub_*``): ICON-D2 120 m from
           the same run as the 10 m wind when ICON is used with
           ``weather="newest"``, otherwise ECMWF 100 m (consistent history).
balancing  control-reserve capacity auction results of the cut-off day C = D-k
           (FCR, aFRR +/-, mFRR +/- average price of the same 4-h block); they
           were published on C-1, so known at every cut-off.  Results for D
           itself appear on D-1 (FCR seen at 09:05, aFRR/mFRR at 12:38 local)
           -> not used (publication time not guaranteed before the cut-off).
EXAA       EXAA 10:15 auction DE price of D (``p_exaa``), only at D-1 12:00
           (results online ~10:20 on D-1).
fuel       TTF and EUA close of the last trading day before the cut-off day,
           gas marginal cost TTF/0.55 + 0.37*EUA, TTF change over 7 days.
targets    ``y`` (price) and ``gen_*`` (actual wind/PV, first LightGBM stage);
           these columns are never used as features.
calendar   weekday, weekend, national holiday, share of states with holiday.

``build(cutoff, n_clusters)`` returns ``rows`` (long), ``days`` (one row per
delivery day, incl. price vectors) and ``meta`` (which source time was used,
checked by ``check_no_lookahead``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

from data_pipeline import backup_sources, balancing, commodities, entsoe_data, exaa, openmeteo_prevday, openmeteo_runs
from data_pipeline.clusters import cluster_columns
from data_pipeline.config import TIMEZONE
from data_pipeline.store import read_parquet
from modeling.cutoffs import CUTOFFS, WEATHER_LAG, Cutoff

MTUS = 96
STATES = ["BB", "BE", "BW", "BY", "HB", "HE", "HH", "MV", "NI", "NW", "RP", "SH", "SL", "SN", "ST", "TH"]


@dataclass
class FeatureSet:
    rows: pd.DataFrame      # index: timestamp (UTC); columns incl. day, mtu, y
    days: pd.DataFrame      # index: delivery day (naive date)
    meta: pd.DataFrame      # index: delivery day; source times used


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def quarter_hours(day: pd.Timestamp) -> pd.DatetimeIndex:
    start = pd.Timestamp(day).tz_localize(TIMEZONE)
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TIMEZONE)
    return pd.date_range(start, end, freq="15min", inclusive="left").tz_convert("UTC")


def _local_day_mtu(index: pd.DatetimeIndex):
    local = index.tz_convert(TIMEZONE)
    return local.tz_localize(None).normalize(), local.hour * 4 + local.minute // 15


def daily_matrix(series: pd.Series) -> pd.DataFrame:
    """Day x 96 MTU matrix by local clock (autumn duplicate averaged, spring gap interpolated)."""
    day, mtu = _local_day_mtu(series.index)
    frame = pd.DataFrame({"day": day, "mtu": mtu, "v": series.to_numpy()})
    matrix = frame.pivot_table(index="day", columns="mtu", values="v", aggfunc="mean")
    matrix = matrix.reindex(columns=range(MTUS)).interpolate(axis=1, limit=4, limit_area="inside")
    full = pd.date_range(matrix.index.min(), matrix.index.max(), freq="D")
    return matrix.reindex(full)


@lru_cache(maxsize=None)
def _prices() -> pd.Series:
    frame = backup_sources.load_prices()
    return frame.set_index("timestamp")["price_eur_mwh"].sort_index()


@lru_cache(maxsize=None)
def _price_matrix() -> pd.DataFrame:
    return daily_matrix(_prices())


@lru_cache(maxsize=None)
def _load_forecast_matrix() -> pd.DataFrame:
    frame = read_parquet(entsoe_data.LOAD_PATH).set_index("timestamp")["load_forecast_mw"]
    return daily_matrix(frame)


@lru_cache(maxsize=None)
def _load_actual_matrix() -> pd.DataFrame:
    frame = read_parquet(entsoe_data.path_for("load_actual")).set_index("timestamp")["load_actual_mw"]
    return daily_matrix(frame)


GEN_TARGETS = {"wind_onshore_mw": "gen_wind_onshore", "wind_offshore_mw": "gen_wind_offshore",
               "solar_mw": "gen_solar"}


@lru_cache(maxsize=None)
def _generation_matrices() -> dict:
    """Actual wind / PV generation (training targets of the first LightGBM stage only)."""
    frame = read_parquet(entsoe_data.path_for("generation")).set_index("timestamp")
    return {short: daily_matrix(frame[col]) for col, short in GEN_TARGETS.items()}


@lru_cache(maxsize=None)
def _commodities() -> pd.DataFrame:
    frame = read_parquet(commodities.PATH)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date")[["ttf_close", "eua_close"]].sort_index()
    full = pd.date_range(frame.index.min(), frame.index.max() + pd.Timedelta(days=7), freq="D")
    return frame.reindex(full).ffill()


@lru_cache(maxsize=None)
def _weather(model: str, n_clusters: int, field: str) -> dict:
    """{issue_time: frame indexed by timestamp} for one model / field."""
    path = openmeteo_runs.MODELS[model].directory(n_clusters) / f"{field}.parquet"
    frame = read_parquet(path)
    return {issue: part.set_index("timestamp").drop(columns="issue_time").sort_index()
            for issue, part in frame.groupby("issue_time")}


def _pick_run(model: str, n_clusters: int, info_time: pd.Timestamp, stamps: pd.DatetimeIndex,
              hours: tuple[int, ...] | None = None):
    """Newest run available at ``info_time`` whose horizon covers ``stamps``
    (optionally only runs with issue hour in ``hours``)."""
    runs = _weather(model, n_clusters, "u10")
    lag = WEATHER_LAG[model]
    hour_start, hour_end = stamps[0].floor("h"), stamps[-1].floor("h")
    usable = (r for r in runs if r + lag <= info_time and (hours is None or r.hour in hours))
    for issue in sorted(usable, reverse=True)[:3]:
        index = runs[issue].index
        if index.min() <= hour_start and index.max() >= hour_end:
            return issue
    return None


def _weather_block(model: str, n_clusters: int, issue, stamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Wind speed and radiation per cluster on the 15-min ``stamps``."""
    clusters = cluster_columns(n_clusters)
    hourly = pd.date_range(stamps[0].floor("h"), stamps[-1].floor("h") + pd.Timedelta(hours=1), freq="h")
    get = lambda field: _weather(model, n_clusters, field)[issue].reindex(hourly)[clusters]  # noqa: E731
    speed = np.sqrt(get("u10") ** 2 + get("v10") ** 2)
    speed_qh = speed.reindex(hourly.union(stamps)).interpolate(method="time", limit_area="inside").reindex(stamps)
    out = {}
    for c in clusters:
        out[f"ws_{c}"] = speed_qh[c].to_numpy()
    for field, short in (("ASWDIR_S", "dir"), ("ASWDIFD_S", "dif")):
        values = get(field).reindex(stamps, method="ffill")   # hourly mean -> its quarter hours
        for c in clusters:
            out[f"{short}_{c}"] = values[c].to_numpy()
    return pd.DataFrame(out, index=stamps)


@lru_cache(maxsize=None)
def _proxy(n_clusters: int, field: str) -> pd.DataFrame | None:
    frame = read_parquet(openmeteo_prevday.directory(n_clusters) / f"{field}.parquet")
    return None if frame is None or frame.empty else frame.set_index("timestamp").sort_index()


def _proxy_block(n_clusters: int, stamps: pd.DatetimeIndex) -> pd.DataFrame | None:
    """ICON-D2 ``previous_day1`` series (training-history proxy, see
    ``data_pipeline.openmeteo_prevday``) on the 15-min ``stamps``."""
    clusters = cluster_columns(n_clusters)
    hourly = pd.date_range(stamps[0].floor("h"), stamps[-1].floor("h") + pd.Timedelta(hours=1), freq="h")
    frames = {f: _proxy(n_clusters, f) for f in ("u10", "v10", "ASWDIR_S", "ASWDIFD_S")}
    if any(f is None for f in frames.values()):
        return None
    get = lambda f: frames[f].reindex(hourly)[clusters]  # noqa: E731
    if get("u10").iloc[:-1].isna().any().any():
        return None
    speed = np.sqrt(get("u10") ** 2 + get("v10") ** 2)
    speed = speed.reindex(hourly.union(stamps)).interpolate(method="time", limit_area="inside").reindex(stamps)
    out = {f"ws_{c}": speed[c].to_numpy() for c in clusters}
    for field, short in (("ASWDIR_S", "dir"), ("ASWDIFD_S", "dif")):
        values = get(field).reindex(stamps, method="ffill")
        for c in clusters:
            out[f"{short}_{c}"] = values[c].to_numpy()
    return pd.DataFrame(out, index=stamps)


def _proxy_hub(n_clusters: int, stamps: pd.DatetimeIndex) -> pd.DataFrame | None:
    """ICON-D2 ``previous_day1`` 120 m wind speed (training-history proxy only)."""
    clusters = cluster_columns(n_clusters)
    u, v = _proxy(n_clusters, "u120"), _proxy(n_clusters, "v120")
    if u is None or v is None:
        return None
    hourly = pd.date_range(stamps[0].floor("h"), stamps[-1].floor("h") + pd.Timedelta(hours=1), freq="h")
    speed = np.sqrt(u.reindex(hourly)[clusters] ** 2 + v.reindex(hourly)[clusters] ** 2)
    speed = speed.reindex(hourly.union(stamps)).interpolate(method="time", limit_area="inside").reindex(stamps)
    return speed.set_axis([f"hub_{c}" for c in clusters], axis=1)


HUB_FIELDS = {"icon_om": ("u120", "v120"), "ecmwf": ("u100", "v100")}


def _hub_block(model: str, n_clusters: int, issue, stamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Hub-height wind speed per cluster on the 15-min ``stamps`` (NaN if the run lacks it)."""
    clusters = cluster_columns(n_clusters)
    u_name, v_name = HUB_FIELDS[model]
    u_runs, v_runs = _weather(model, n_clusters, u_name), _weather(model, n_clusters, v_name)
    if issue is None or issue not in u_runs or issue not in v_runs:
        return pd.DataFrame(np.nan, index=stamps, columns=[f"hub_{c}" for c in clusters])
    hourly = pd.date_range(stamps[0].floor("h"), stamps[-1].floor("h") + pd.Timedelta(hours=1), freq="h")
    speed = np.sqrt(u_runs[issue].reindex(hourly)[clusters] ** 2 + v_runs[issue].reindex(hourly)[clusters] ** 2)
    speed = speed.reindex(hourly.union(stamps)).interpolate(method="time", limit_area="inside").reindex(stamps)
    return speed.set_axis([f"hub_{c}" for c in clusters], axis=1)


BALANCING_COLUMNS = {("FCR", "negpos"): "bal_fcr", ("aFRR", "pos"): "bal_afrr_pos",
                     ("aFRR", "neg"): "bal_afrr_neg", ("mFRR", "pos"): "bal_mfrr_pos",
                     ("mFRR", "neg"): "bal_mfrr_neg"}


@lru_cache(maxsize=None)
def _balancing() -> pd.DataFrame:
    """Capacity prices [EUR/MW/h] indexed by (local delivery date, local block start hour)."""
    frame = read_parquet(balancing.CAPACITY_PATH)
    if frame is None or frame.empty:
        return pd.DataFrame(columns=list(BALANCING_COLUMNS.values()))
    frame = frame.assign(name=[BALANCING_COLUMNS.get((t, d)) for t, d in zip(frame["product_type"], frame["direction"])])
    frame = frame.dropna(subset=["name"])
    local = frame["block_start"].dt.tz_convert(TIMEZONE)
    frame = frame.assign(day=pd.to_datetime(frame["date"]).dt.normalize(), block=local.dt.hour // 4 * 4)
    return frame.pivot_table(index=["day", "block"], columns="name", values="price_avg", aggfunc="mean")


@lru_cache(maxsize=None)
def _exaa_matrix() -> pd.DataFrame:
    """EXAA 10:15 auction, DE grey power, 15-min prices: day x 96 MTU."""
    frame = read_parquet(exaa.PATH)
    if frame is None or frame.empty:
        return pd.DataFrame(columns=range(MTUS))
    frame = frame[(frame["auction"] == "grey") & (frame["market"] == "DE") & (frame["resolution"] == "15min")]
    return daily_matrix(frame.set_index("timestamp")["price"].sort_index())


EXAA_CUTOFFS = {"D-1_1200"}          # EXAA results (~10:20 D-1) only used at the last cut-off


def _add_weather_aggregates(block: pd.DataFrame, n_clusters: int, prefix: str) -> pd.DataFrame:
    clusters = cluster_columns(n_clusters)
    ws = block[[f"ws_{c}" for c in clusters]]
    rad = block[[f"dir_{c}" for c in clusters]].to_numpy() + block[[f"dif_{c}" for c in clusters]].to_numpy()
    block[f"{prefix}ws_mean"] = ws.mean(axis=1)
    block[f"{prefix}ws3_mean"] = (ws.clip(upper=25) ** 3).mean(axis=1)
    block[f"{prefix}rad_mean"] = np.nanmean(rad, axis=1)
    return block


@lru_cache(maxsize=None)
def _holiday_tables(years: tuple[int, ...]):
    national = holidays.Germany(years=years)
    states = [holidays.Germany(subdiv=s, years=years) for s in STATES]
    return national, states


def calendar_features(days: pd.DatetimeIndex) -> pd.DataFrame:
    national, states = _holiday_tables(tuple(sorted(set(days.year))))
    out = pd.DataFrame(index=days)
    for wd in range(7):
        out[f"weekday_{wd}"] = (days.weekday == wd).astype(int)
    out["is_weekend"] = (days.weekday >= 5).astype(int)
    out["is_holiday"] = [int(d.date() in national) for d in days]
    out["holiday_share"] = [np.mean([d.date() in s for s in states]) for d in days]
    return out


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------
def build(cutoff: Cutoff, n_clusters: int, start, end, weather: str = "newest",
          icon_proxy: bool = False) -> FeatureSet:
    """Feature table for delivery days ``start`` .. ``end`` (inclusive, local dates).

    ``weather="newest"``: newest ICON-D2 run available at the cut-off (updates
    every 3 h: 03Z for 07-09:00, 06Z for 10-12:00).  ``weather="fixed00"``:
    always the 00Z ICON-D2 run of D-1 (one fixed daily run, as Eiser et al.).
    D-2 / D-3 use ECMWF 00Z in both modes.

    ``icon_proxy=True``: for D-1 days without any ICON-D2 single run (before
    2026-04) use the ICON-D2 ``previous_day1`` series instead (training
    history only; ``meta["icon_proxy"]`` marks these days - never use them as
    test days: the stitched series contains runs up to D 21Z)."""
    assert weather in ("newest", "fixed00")
    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    k = cutoff.days_ahead
    prices, pmat = _prices(), _price_matrix()
    load_fc, load_act = _load_forecast_matrix(), _load_actual_matrix()
    fuel = _commodities()
    clusters = cluster_columns(n_clusters)

    row_parts, meta_records, day_records = [], [], []
    for day in days:
        stamps = quarter_hours(day)
        info = cutoff.information_time(day).tz_convert("UTC")
        record = {"day": day, "cutoff": cutoff.at(day), "information_time": info}

        # ---- weather --------------------------------------------------------
        ec_issue = _pick_run("ecmwf", n_clusters, info, stamps)
        record["ecmwf_issue"] = ec_issue
        if ec_issue is None:
            ecmwf = pd.DataFrame(np.nan, index=stamps,
                                 columns=[f"{p}_{c}" for p in ("ws", "dir", "dif") for c in clusters])
        else:
            ecmwf = _weather_block("ecmwf", n_clusters, ec_issue, stamps)
        primary = ecmwf.copy()
        record["icon_issue"] = None
        record["icon_proxy"] = False
        if cutoff.uses_icon:
            icon_issue = _pick_run("icon_om", n_clusters, info, stamps,
                                   hours=(0,) if weather == "fixed00" else None)
            record["icon_issue"] = icon_issue
            if icon_issue is not None:
                primary = _weather_block("icon_om", n_clusters, icon_issue, stamps).combine_first(ecmwf)
            elif icon_proxy and (proxy := _proxy_block(n_clusters, stamps)) is not None:
                primary = proxy.combine_first(ecmwf)
                record["icon_proxy"] = True
        block = _add_weather_aggregates(primary, n_clusters, "")
        # hub height: ICON 120 m (newest-run mode, D-1) else ECMWF 100 m
        if cutoff.uses_icon and weather == "newest" and record["icon_issue"] is not None:
            hub = _hub_block("icon_om", n_clusters, record["icon_issue"], stamps)
            hub = hub.combine_first(_hub_block("ecmwf", n_clusters, ec_issue, stamps).set_axis(hub.columns, axis=1))
            record["hub_source"] = "icon_120m"
        elif record["icon_proxy"] and (hub := _proxy_hub(n_clusters, stamps)) is not None:
            hub = hub.combine_first(_hub_block("ecmwf", n_clusters, ec_issue, stamps).set_axis(hub.columns, axis=1))
            record["hub_source"] = "icon_120m_proxy"
        else:
            hub = _hub_block("ecmwf", n_clusters, ec_issue, stamps)
            record["hub_source"] = "ecmwf_100m"
        block = block.join(hub)
        if cutoff.uses_icon:       # ECMWF area means as a second opinion
            ec_agg = _add_weather_aggregates(ecmwf.copy(), n_clusters, "ec_")
            block = block.join(ec_agg[["ec_ws_mean", "ec_ws3_mean", "ec_rad_mean"]])
        newest = record["icon_issue"] or ec_issue
        block["run_age_h"] = ((stamps - newest).total_seconds() / 3600) if newest is not None else np.nan
        if record["icon_proxy"]:
            block["run_age_h"] = 25.0          # previous_day1: ~24-27 h lead

        # ---- prices, load, fuel --------------------------------------------
        _, mtu = _local_day_mtu(stamps)
        block["mtu"] = mtu
        block["hour"] = mtu // 4
        last_known = day - pd.Timedelta(days=k)
        record["price_last_day"] = last_known
        lag_days = {"p_last": last_known, "p_last2": last_known - pd.Timedelta(days=1),
                    "p_week": day - pd.Timedelta(days=7)}
        for name, lag_day in lag_days.items():
            vector = pmat.loc[lag_day].to_numpy() if lag_day in pmat.index else np.full(MTUS, np.nan)
            block[name] = vector[mtu]
        if cutoff.has_load_forecast and day in load_fc.index:
            load = load_fc.loc[day].to_numpy()
            record["load_source"] = "forecast_D"
        else:
            week = day - pd.Timedelta(days=7)
            load = load_act.loc[week].to_numpy() if week in load_act.index else np.full(MTUS, np.nan)
            record["load_source"] = "actual_D-7"
        block["load"] = load[mtu]
        # rolling statistics over the 7 newest known days (D-k-6 .. D-k), same MTU
        known = [last_known - pd.Timedelta(days=i) for i in range(7)]
        window = pmat.reindex(known).to_numpy()[:, mtu]
        block["p_roll7_mean"] = np.nanmean(window, axis=0)
        block["p_roll7_std"] = np.nanstd(window, axis=0)
        for short, matrix in _generation_matrices().items():   # targets, never features
            block[short] = matrix.loc[day].to_numpy()[mtu] if day in matrix.index else np.nan
        block["load_daily_mean"] = np.nanmean(load)

        # control reserve capacity prices of the cut-off day (published on D-k-1)
        bal = _balancing()
        record["balancing_day"] = last_known
        local_hours = stamps.tz_convert(TIMEZONE).hour
        for name in BALANCING_COLUMNS.values():
            values = [bal[name].get((last_known, h // 4 * 4), np.nan) if name in bal else np.nan
                      for h in local_hours]
            block[name] = values
        # EXAA 10:15 auction of D (only at the last cut-off)
        record["exaa_used"] = False
        if cutoff.name in EXAA_CUTOFFS and day in _exaa_matrix().index:
            block["p_exaa"] = _exaa_matrix().loc[day].to_numpy()[mtu]
            record["exaa_used"] = bool(np.isfinite(block["p_exaa"]).any())
        else:
            block["p_exaa"] = np.nan

        fuel_day = cutoff.at(day).tz_localize(None).normalize() - pd.Timedelta(days=1)
        record["fuel_date"] = fuel_day
        ttf, eua = fuel.loc[fuel_day, ["ttf_close", "eua_close"]] if fuel_day in fuel.index else (np.nan, np.nan)
        week_ago = fuel_day - pd.Timedelta(days=7)
        ttf_week = fuel.loc[week_ago, "ttf_close"] if week_ago in fuel.index else np.nan
        day_feats = {"ttf": ttf, "eua": eua, "gas_cost": ttf / 0.55 + 0.37 * eua, "ttf_chg7": ttf - ttf_week}
        last_vec = pmat.loc[last_known] if last_known in pmat.index else pd.Series(np.nan, index=range(MTUS))
        day_feats.update({"p_last_mean": last_vec.mean(), "p_last_min": last_vec.min(),
                          "p_last_max": last_vec.max(), "p_last_std": last_vec.std()})
        for name, lag_day in lag_days.items():
            vector = pmat.loc[lag_day] if lag_day in pmat.index else pd.Series(np.nan, index=range(MTUS))
            for m in range(MTUS):
                day_feats[f"{name}_vec_{m:02d}"] = vector.iloc[m]
        for col in ("ws_mean", "ws3_mean", "rad_mean"):
            day_feats[f"day_{col}"] = block[col].mean()
        day_records.append({"day": day, **day_feats})

        block["day"] = day
        block["y"] = prices.reindex(stamps).to_numpy()
        row_parts.append(block)
        meta_records.append(record)

    rows = pd.concat(row_parts).rename_axis("timestamp")
    day_table = pd.DataFrame(day_records).set_index("day").join(calendar_features(days))
    meta = pd.DataFrame(meta_records).set_index("day")
    # day-level scalars that the row models use
    scalar = [c for c in day_table.columns if "_vec_" not in c]
    rows = rows.join(day_table[scalar], on="day")
    return FeatureSet(rows=rows, days=day_table, meta=meta)


def check_no_lookahead(features: FeatureSet, cutoff: Cutoff) -> None:
    """Raise if any source used for a day was published after the cut-off."""
    meta = features.meta
    info = meta["information_time"]
    for model, column in (("ecmwf", "ecmwf_issue"), ("icon_om", "icon_issue")):
        used = meta[column].dropna()
        if len(used):
            published = pd.to_datetime(used, utc=True) + WEATHER_LAG[model]
            bad = published > info.loc[used.index]
            assert not bad.any(), f"{cutoff.name}: {model} run after cut-off on {list(used.index[bad])[:3]}"
    if not cutoff.uses_icon:
        assert meta["icon_issue"].isna().all(), f"{cutoff.name}: ICON used beyond 48 h"
    cutoff_day = pd.to_datetime(meta["cutoff"].map(lambda t: t.tz_localize(None).normalize()))
    # prices of day X are published on X-1 ~13:00 -> known up to the cut-off day
    assert (meta["price_last_day"] <= cutoff_day).all(), f"{cutoff.name}: unknown price day used"
    assert (meta["fuel_date"] < cutoff_day).all(), f"{cutoff.name}: same-day fuel close used"
    if not cutoff.has_load_forecast:
        assert (meta["load_source"] != "forecast_D").all(), f"{cutoff.name}: load forecast before publication"
    if "balancing_day" in meta:   # capacity results of day X are published on X-1
        assert (meta["balancing_day"] <= cutoff_day).all(), f"{cutoff.name}: balancing results of D used"
    if cutoff.name not in EXAA_CUTOFFS:
        assert not meta["exaa_used"].any(), f"{cutoff.name}: EXAA used before 12:00 cut-off"
    if not cutoff.uses_icon:
        assert (meta["hub_source"] == "ecmwf_100m").all()
    p_week = features.days.index - pd.Timedelta(days=7)
    assert (p_week <= cutoff_day.reindex(features.days.index)).all()
