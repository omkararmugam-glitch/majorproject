"""Rolling site-local predictions. Each row represents one elapsed hour of energy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG

WINDOWS = {"Hours": (24, 1), "Days": (168, 24), "Weeks": (672, 168), "Month": (720, 24)}
HOUR = pd.Timedelta(hours=1)


def first_hour(now, zone):
    local = pd.Timestamp(now).tz_convert(zone)
    return local - pd.Timedelta(minutes=local.minute, seconds=local.second,
                                microseconds=local.microsecond, nanoseconds=local.nanosecond) + HOUR


def low_output_days(power: pd.Series, sun: np.ndarray, start: pd.Timestamp) -> int:
    """Count consecutive complete near-zero days against a preceding daytime baseline."""
    days = pd.DataFrame({"power": power, "sun": sun})
    days["bright"] = days.power.where(days.sun >= 0.25)
    daily = days.resample("D").agg(rows=("power", "count"), hours=("bright", "count"),
                                  peak=("bright", "max"))
    # Review only the last three full days. Gaps and darkness are not observations of zero.
    end = start.normalize()
    days_to_check = pd.date_range(end=end, periods=4, freq="D")[:-1]
    check = daily.reindex(days_to_check)
    reference = daily.loc[daily.index < days_to_check[0]].tail(60)
    reference = reference.loc[(reference.rows >= 20) & (reference.hours >= 4), "peak"]
    if len(reference) < 14:
        return 0
    threshold = reference.quantile(.9) * .01
    if threshold <= 0:
        return 0
    low = (check.rows >= 20) & (check.hours >= 4) & (check.peak <= threshold)
    return int(low.iloc[::-1].cumprod().sum())


def blend_first_day(frame, history):
    """Blend completed kWh readings by local clock hour. Skip stale or sparse windows."""
    grid = frame.index[:24]
    start = grid[0]
    week = history.loc[(history.index >= start - 168 * HOUR) & (history.index < start - HOUR)]
    if week.empty or week.index.max() < start - 6 * HOUR:
        return
    by_hour = week.groupby(week.index.hour)
    typical = by_hour.median().where(by_hour.count() >= 4).reindex(grid.hour).to_numpy()
    yesterday = week.reindex(grid - 24 * HOUR).to_numpy()
    base = frame.loc[grid, "kWh"].to_numpy()
    valid = (base > 0) & np.isfinite(typical) & np.isfinite(yesterday)
    valid &= (grid - 24 * HOUR).hour == grid.hour
    cap = frame.attrs["capacity"]
    valid &= (yesterday <= cap) & (typical <= cap)
    estimate = .35 * base + .35 * yesterday + .30 * typical
    frame.loc[grid[valid], "kWh"] = estimate[valid]
    frame.loc[grid[valid], "source"] = "Recent production blend"
    bounds(frame)


def profile(record, meta, start, *, blend=False, adaptive=False, midpoint=False, damped=False):
    """Fit recent same-hour production per unit of clear-sky irradiance, using completed hours only."""
    import pvlib

    if CFG.TARGET not in record or CFG.TIME_COL not in record:
        raise ValueError("Upload timestamped AC power readings for this site.")
    t = pd.DatetimeIndex(pd.to_datetime(record[CFG.TIME_COL], errors="coerce"))
    if t.tz is not None:
        t = t.tz_convert(start.tz).tz_localize(None)
    power = pd.Series(pd.to_numeric(record[CFG.TARGET], errors="coerce").to_numpy(float), index=t)
    cutoff = (start - HOUR).tz_localize(None)
    power = power[(t < cutoff) & np.isfinite(power) & (power >= 0)].sort_index()
    power = power[~power.index.duplicated()]
    if len(power) < 48:
        raise ValueError("At least two days of hourly production readings are needed.")
    power = power.loc[power.index[-1] - pd.Timedelta(days=3653):]
    step = power.index.to_series().diff().median()
    if pd.isna(step) or step > HOUR:
        raise ValueError("Use hourly or more frequent production readings.")
    groups = power.resample("h")
    hourly = groups.mean().where(groups.count() >= 0.8 * HOUR / step).dropna()
    past = hourly.index.tz_localize(start.tz, ambiguous="NaT", nonexistent="NaT")
    hourly = hourly[~past.isna()]
    past = past.dropna()
    if len(past) < 48 or hourly.max() <= 0:
        raise ValueError("Too few complete hours with usable production. Check the upload in Data Hub.")
    future = pd.date_range(start, periods=720, freq="h")
    times = past.append(future)
    if midpoint:
        # Hourly targets are interval means. Sample clear sky at each interval center.
        times = times + HOUR / 2
    location = pvlib.location.Location(meta["latitude"], meta["longitude"], altitude=meta.get("altitude_m") or 0)
    pos = location.get_solarposition(times)
    clear = location.get_clearsky(times, solar_position=pos)
    sun = clear.ghi
    if meta.get("tilt") is not None and meta.get("azimuth") is not None:
        sun = pvlib.irradiance.get_total_irradiance(
            meta["tilt"], meta["azimuth"], pos.apparent_zenith, pos.azimuth,
            clear.dni, clear.ghi, clear.dhi).poa_global
    x, target = np.split(sun.fillna(0).to_numpy() / 1000, [len(past)])
    age = np.asarray((past[-1] - past) / HOUR) / 24
    weight = np.exp2(-age / 14)
    if not np.any((x > 0) & (hourly.to_numpy() > 0)):
        raise ValueError("No daytime production was found. Check the site clock and coordinates.")
    num = pd.Series(weight * x * hourly.to_numpy()).groupby(past.hour).sum()
    den = pd.Series(weight * x**2).groupby(past.hour).sum()
    if den.sum() <= 0:
        raise ValueError("No recent daylight hours are available.")
    slope = (num + 0.1 * num.sum() / den.sum()) / (den + 0.1)
    scale = slope.reindex(future.hour, fill_value=num.sum() / den.sum()).to_numpy()
    ceiling = float(meta.get("rated_capacity_w") or meta.get("nameplate_capacity_w") or hourly.max())
    recent = np.clip(target * scale, 0, ceiling) / 1000
    frame = pd.DataFrame({"kWh": recent, "weather": False}, index=future)
    frame.attrs.update(capacity=ceiling / 1000, climate="Recent site history")
    frame.attrs["low_output_days"] = low_output_days(pd.Series(hourly.to_numpy(), index=past), x, start - HOUR)
    # Daily production relative to the fitted clear-sky curve. Avoid sparse days and sensor gaps.
    expected = x * slope.reindex(past.hour).to_numpy()
    days = pd.DataFrame({"actual": hourly.to_numpy(), "expected": expected}, index=past)
    daily = days.resample("D").sum()
    ratio = (daily.actual / daily.expected).where((days.resample("D").size() >= 20) & (daily.expected > 0)).dropna()
    frame["low"], frame["high"] = np.nan, np.nan
    if adaptive:
        # Correct persistent changes in output relative to the same season in prior years.
        end = start.normalize()
        complete = daily.actual.where(days.resample("D").size() == 24).dropna()
        complete = complete[complete.index < end]
        prior = complete[complete.index < end - pd.Timedelta(days=300)]
        offsets = np.arange(1, 61)
        dates = end.tz_localize(None) - pd.to_timedelta(offsets, unit="D")
        totals = complete.copy()
        totals.index = totals.index.tz_localize(None)
        now = totals.reindex(dates).to_numpy()
        factors = {}
        for year in range(1, 4):
            ref = totals.reindex(dates - pd.DateOffset(years=year)).to_numpy()
            ok = np.isfinite(now) & np.isfinite(ref)
            if ok.sum() >= 30 and ref[ok].sum() > 0:
                factors[year] = np.clip(now[ok].sum() / ref[ok].sum(), .75, 1.25)
    if len(ratio) >= 7:
        frame.attrs["climate"] = "Recent site history (limited seasons)"
        for date in future.normalize().unique():
            distance = abs(ratio.index.dayofyear - date.dayofyear)
            sample = ratio[np.minimum(distance, 366 - distance) <= 30]
            # Only use historical seasonal means if more than one season is represented.
            multi = len(sample) >= 30 and (sample.index[-1] - sample.index[0]).days > 300
            if len(sample) < 7:
                sample = ratio.tail(42)
            mask = future.normalize() == date
            lead = np.arange(len(future))[mask] / 24
            if adaptive:
                estimates = []
                for year, factor in factors.items():
                    center = date - pd.DateOffset(years=year)
                    neighbors = prior.loc[center - pd.Timedelta(days=21):center + pd.Timedelta(days=21)]
                    if len(neighbors) >= 21:
                        estimates.append(neighbors.mean() * factor / 1000)
                if estimates and mask.sum() == 24 and recent[mask].sum() > 0:
                    frame.attrs["climate"] = "Adaptive seasonal history"
                    strength = np.clip((lead - 1) / 7, 0, 1) * min(.65, .35 + .15*(len(estimates)-1))
                    change = np.clip(np.mean(estimates) / recent[mask].sum(), .5, 1.5)
                    frame.loc[mask, "kWh"] = recent[mask] * (1 + strength * (change - 1))
            elif multi:
                frame.attrs["climate"] = "Seasonal site history"
                season_weight = np.minimum(lead / 14, 1)
                if damped:
                    # Shrink sparse seasonal estimates toward the current site profile.
                    season_weight *= .5
                frame.loc[mask, "kWh"] = recent[mask] * (1 + season_weight * (sample.mean() - 1))
            q = sample.quantile([.1, .9]).to_numpy()
            frame.loc[mask, "low"] = recent[mask] * q[0]
            frame.loc[mask, "high"] = recent[mask] * q[1]
    frame["source"] = "Site history"
    bounds(frame)
    if blend:
        blend_first_day(frame, pd.Series(hourly.to_numpy() / 1000, index=past))
    return frame, past[-1]


def bounds(frame):
    ceiling = frame.attrs.get("capacity", np.inf)
    frame["kWh"] = frame.kWh.clip(0, ceiling)
    frame["low"] = np.minimum(frame.low, frame.kWh).clip(0, ceiling)
    frame["high"] = np.maximum(frame.high, frame.kWh).clip(0, ceiling)


def seasonal(frame, daily_wh):
    """Scale the hourly site shape with same-season ERA5 energy from past complete years."""
    values = daily_wh.dropna().copy() / 1000
    dates = pd.DatetimeIndex(values.index)
    for offset in range(0, len(frame) - 23, 24):
        mask = frame.index[offset:offset+24]
        day = mask[12]
        dist = abs(dates.dayofyear - day.dayofyear)
        near = values[np.minimum(dist, 366 - dist) <= 7]
        if len(near) < 30 or len(set(pd.DatetimeIndex(near.index).year)) < 3:
            continue
        total = frame.loc[mask, "kWh"].sum()
        if total <= 0:
            continue
        shape = frame.loc[mask, "kWh"] / total
        strength = min(1, (7 + offset / 24) / 14)
        frame.loc[mask, "kWh"] = shape * ((1 - strength) * total + strength * near.mean())
        frame.loc[mask, "low"] = shape * near.quantile(.1)
        frame.loc[mask, "high"] = shape * near.quantile(.9)
        frame.loc[mask, "source"] = "Seasonal blend"
        frame.attrs["climate"] = "ERA5 seasonal history"
    bounds(frame)


def apply_weather(frame, model, wx):
    """Align UTC weather to site hours. Never extrapolate or bridge absent hourly rows."""
    times = pd.DatetimeIndex(pd.to_datetime(wx["time_utc"], utc=True))
    grid = frame.index[:168]
    utc = grid.tz_convert("UTC")
    left, right = utc.floor("h"), utc.ceil("h")
    ratio = np.asarray((utc - left) / HOUR)

    instant = "averaging" in wx and wx["averaging"].eq("instant").all()

    def align(data):
        values = pd.Series(np.asarray(data, dtype=float), index=times)
        values = values[~values.index.duplicated(keep=False)]
        if instant:
            # Integrate the piecewise-linear forecast over a full elapsed hour.
            # At 05:30 the three UTC samples have weights 1/8, 3/4, 1/8.
            a = values.reindex(left).to_numpy()
            b = values.reindex(left + HOUR).to_numpy()
            c = values.reindex(right + HOUR).to_numpy()
            first = .5 * (1 - ratio)**2
            last = .5 * ratio**2
            return first*a + (1 - first - last)*b + last*c
        a, b = values.reindex(left).to_numpy(), values.reindex(right).to_numpy()
        return a * (1 - ratio) + b * ratio

    power = np.asarray(model.power(wx), dtype=float)
    watts = align(np.where(np.isfinite(power) & (power >= 0), power, np.nan))
    ok = np.isfinite(watts) & (watts >= 0)
    for name, key in [("irradiance", getattr(model, "irradiance", "ghi")), ("air_C", "temp_air"),
                      ("wind_ms", "wind_speed"), ("cloud_pct", "cloud_cover")]:
        if key in wx:
            raw = pd.to_numeric(wx[key], errors="coerce")
            if name == "cloud_pct":
                raw = raw.where(raw.between(0, 100))
            elif name != "air_C":
                raw = raw.where(raw >= 0)
            val = align(raw)
            if name == "cloud_pct":
                val[(val < 0) | (val > 100)] = np.nan
            else:
                ok &= np.isfinite(val)
                if name != "air_C":
                    ok &= val >= 0
            frame.loc[grid, name] = val
    idx = grid[ok]
    if not len(idx):
        return
    # All-sky irradiance already includes cloud attenuation. Use cloud to widen
    # the scenario spread, never apply a second attenuation to the power.
    cloud = frame.loc[idx, "cloud_pct"].fillna(50).to_numpy() if "cloud_pct" in frame else 50.
    spread = .1 + .2 * (1 - abs(cloud - 50) / 50)
    w = 1 - .35 * np.clip((np.flatnonzero(ok) - 48) / 120, 0, 1)
    forecast = watts[ok] / 1000
    base = frame.loc[idx, "kWh"].to_numpy()
    estimate = w * forecast + (1 - w) * base
    frame.loc[idx, "kWh"] = estimate
    frame.loc[idx, "weather"] = True
    frame.loc[idx, "source"] = np.where(w == 1, "Weather", "Weather blend")
    for col, sign in [("low", -1), ("high", 1)]:
        local = frame.loc[idx, col].fillna(pd.Series(base, index=idx)).to_numpy()
        frame.loc[idx, col] = w * forecast * (1 + sign * spread) + (1 - w) * local
    bounds(frame)


def buckets(frame, window):
    n, size = WINDOWS[window]
    subset = frame.iloc[:n]
    result = subset.groupby(np.arange(n) // size).agg({"kWh": "sum", "weather": "sum"})
    groups = subset.groupby(np.arange(n) // size)
    result["Average kW"] = result.kWh / size
    result["Peak kW"] = groups.kWh.max()
    result["Low kWh"] = groups.low.sum(min_count=size)
    result["High kWh"] = groups.high.sum(min_count=size)
    result.index = subset.index[::size]
    result.index.name = "Starting"
    return result.rename(columns={"weather": "Weather hours"})


def details(frame):
    result = frame.copy()
    result.insert(0, "Day", np.arange(len(result)) // 24 + 1)
    result.insert(1, "Week", np.arange(len(result)) // 168 + 1)
    result["Average kW"] = result.kWh  # one elapsed hour per row
    result.index.name = "Hour starting"
    return result.drop(columns="weather").rename(columns={
        "source": "Source", "low": "Low kWh", "high": "High kWh", "irradiance": "Irradiance W/m2",
        "air_C": "Air C", "wind_ms": "Wind m/s", "cloud_pct": "Cloud %"})


def daily_rows(frame):
    """Each rolling day covers exactly 24 elapsed hours including DST transitions."""
    result = buckets(frame, "Month")
    result.insert(0, "Day", np.arange(1, 31))
    result.insert(1, "Week", np.arange(30) // 7 + 1)
    return result

