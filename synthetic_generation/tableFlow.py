"""Generate synthetic chest-tube tables calibrated to the real patient cohort."""
import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

DEFAULT_SEED = 20240601
DEFAULT_PATIENTS = 100
DEFAULT_REAL_DIR = Path(__file__).resolve().parent.parent / "original_patient_statistics"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "synthetic_data"

READING_INTERVAL_HOURS = 1 / 6
READING_MISSING_PROBABILITY = 0.005
TOPTIMAL_FLOOR_HOURS = 24.0
AIR_THRESHOLD = 30.0
AIR_WINDOW_HOURS = 8.0
FLUID_LIMIT_PER_KG = 5.0  # mL per kg of body weight per 24 h.

# The real tables have no weights, so each synthetic patient gets one. Means are the
# measured weights of Canadians aged 60 to 79 (Canadian Health Measures Survey, cycle 1).
# The even sex split and the 19% spread are estimates.
WEIGHT_MEAN_KG = {"M": 84.1, "F": 70.9}
WEIGHT_SIGMA = 0.19
WEIGHT_RANGE_KG = (42.0, 150.0)

# (knee, limit) pairs for soft_cap. Values approach the limit but never sit on it.
# Air and fluid limits are 1.2 x the real maximum; real pressure saturates at 4.91.
AIR_CAP = (4600.0, 6600.0)
FLUID_CAP = (3000.0, 4150.0)
PRESSURE_CAP = (4.3, 5.0)
PRESSURE_FLOOR = (0.0, 0.3)  # Applied to -pressure; the real minimum is -0.11.
FLUID_MAX_STEP = 180.0  # 1.2 x the largest real rise between two readings.

CXR_FINDINGS = ["Effusion", "PneumothoraxSize", "SubcuEmphysema"]
MAX_ATTEMPTS = 400


def compute_toptimal(g, cxr=None, floor=24.0, air_thr=30.0, air_hours=8.0,
                     kg=77.5, use_fluid=True, use_cxr=True):
    """Compute the earliest clinically optimal removal time for one patient.

    Pass the patient's own weight as `kg`; the default is the average expected weight.
    """
    g = g.sort_values("Timestamp").copy()
    if g.empty:
        return np.nan
    th = ((g["Timestamp"] - g["Timestamp"].iloc[0]).dt.total_seconds() / 3600.0).values
    air = g["AirLeakFlow"].to_numpy(dtype=float)
    fl = g["LOWESSFluidOutput"].to_numpy(dtype=float)

    for i in range(len(g)):
        if th[i] < air_hours:
            continue
        ok = bool(np.max(air[(th > th[i] - air_hours) & (th <= th[i])]) <= air_thr)
        if ok and use_fluid:
            w = min(24.0, th[i])
            j = int(np.searchsorted(th, th[i] - w, side="left"))
            fluid_rate = (fl[i] - fl[j]) / max(w, 1e-9) * 24.0
            ok = bool(fluid_rate <= FLUID_LIMIT_PER_KG * kg)
        if ok and use_cxr and cxr is not None:
            prior = cxr[pd.to_datetime(cxr["EventDate"]) <= g["Timestamp"].iloc[i]]
            if len(prior):
                last = prior.iloc[-1]
                ok = all(last[c] in ("Z", "O") for c in [
                    "Effusion", "PneumothoraxSize", "SubcuEmphysema"
                ])
        if ok:
            return float(max(floor, th[i]))
    return np.nan


def first_air_resolution_time(patient_flow, air_threshold=30.0, window_hours=8.0):
    patient_flow = patient_flow.sort_values("Timestamp")
    if patient_flow.empty:
        return np.nan
    elapsed = (
        (patient_flow["Timestamp"] - patient_flow["Timestamp"].iloc[0])
        .dt.total_seconds()
        .to_numpy()
        / 3600.0
    )
    air = patient_flow["AirLeakFlow"].to_numpy(dtype=float)
    for index, hour in enumerate(elapsed):
        if hour < window_hours:
            continue
        window = air[(elapsed > hour - window_hours) & (elapsed <= hour)]
        if window.size and window.max() <= air_threshold:
            return float(hour)
    return np.nan


def round_numeric_columns(df):
    if isinstance(df, pd.DataFrame):
        def _round_column(col):
            if col.name == "LOWESSFluidOutput":
                return col.round(0)
            if pd.api.types.is_numeric_dtype(col):
                return col.round(3)
            return col
        return df.apply(_round_column)
    return round(df, 3)


def soft_cap(values, cap):
    """Bend values above the knee smoothly toward the limit, without a plateau."""
    knee, limit = cap
    values = np.asarray(values, dtype=float)
    excess = np.maximum(values - knee, 0.0)
    return np.minimum(values, knee) + (limit - knee) * (1 - np.exp(-excess / (limit - knee)))


def truncated_lognormal(rng, median, sigma, low, high):
    """Draw one lognormal value inside [low, high] by redrawing, not clipping."""
    while True:
        value = median * np.exp(rng.normal(0, sigma))
        if low <= value <= high:
            return float(value)


def draw_weight(rng):
    """Sex and a plausible body weight in kg."""
    sex = "M" if rng.random() < 0.5 else "F"
    median = WEIGHT_MEAN_KG[sex] * np.exp(-WEIGHT_SIGMA ** 2 / 2)
    return sex, round(truncated_lognormal(rng, median, WEIGHT_SIGMA, *WEIGHT_RANGE_KG), 1)


def ar1(rng, n, phi):
    """Stationary AR(1) series with unit variance."""
    noise = rng.normal(size=n)
    series = np.empty(n)
    series[0] = noise[0]
    scale = np.sqrt(1 - phi ** 2)
    for index in range(1, n):
        series[index] = phi * series[index - 1] + scale * noise[index]
    return series


def on_off(rng, n, off_share, off_hours, start_off=None):
    """Random on/off mask (True is off) with a given off share and mean off-run length."""
    leave = min(1.0, READING_INTERVAL_HOURS / off_hours)
    enter = min(1.0, leave * off_share / max(1 - off_share, 1e-6))
    draws = rng.random(n)
    mask = np.empty(n, dtype=bool)
    state = rng.random() < (off_share if start_off is None else start_off)
    for index in range(n):
        mask[index] = state
        state = draws[index] >= leave if state else draws[index] < enter
    return mask


def load_reference(reference_dir=DEFAULT_REAL_DIR):
    """Summarize each real patient into the few quantities the generator borrows."""
    reference_dir = Path(reference_dir)
    flow = pd.read_csv(
        reference_dir / "flow_pump_events.tab",
        sep="\t",
        dtype={"StudyID": str},
        parse_dates=["Timestamp"],
    ).sort_values(["StudyID", "Timestamp"])
    removal = pd.read_csv(
        reference_dir / "ct_removal_time.tab", sep="\t", dtype={"StudyID": str}
    ).set_index("StudyID")["TOptimal"]

    rows = []
    for study_id, patient in flow.groupby("StudyID", sort=True):
        fluid = patient["LOWESSFluidOutput"]
        pressure = patient["MeasuredPleuralPressure"]
        duration = (
            patient["Timestamp"].iloc[-1] - patient["Timestamp"].iloc[0]
        ).total_seconds() / 3600.0
        rows.append({
            "StudyID": study_id,
            "DurationHours": duration,
            "TOptimal": pd.to_numeric(removal.get(study_id), errors="coerce"),
            "ResolutionHours": first_air_resolution_time(patient),
            "AirMedian": float(patient["AirLeakFlow"].median()),
            "FluidInitial": float(fluid.iloc[0]),
            "FluidRate": float(fluid.max() - fluid.iloc[0]) / duration * 24.0,
            "PressureMean": float(pressure.mean()),
            "PressureStepStd": float(pressure.diff().std()),
            "PressureLag1": float(pressure.autocorr(lag=1)),
            "PressureLag1h": float(pressure.autocorr(lag=6)),
            "StartHour": int(patient["Timestamp"].iloc[0].hour),
        })
    reference = pd.DataFrame(rows)
    if reference["TOptimal"].notna().sum() == 0:
        raise ValueError(f"No matching patient profiles in {reference_dir}")
    return reference


def sample_profiles(profiles, count, rng):
    """Use every real profile once, then add the extra set that best keeps the means."""
    size = len(profiles)
    if count <= size:
        return profiles.iloc[rng.choice(size, size=count, replace=False)].reset_index(drop=True)
    repeats, extra = divmod(count, size)
    indices = np.tile(np.arange(size), repeats)
    if extra:
        columns = ["DurationHours", "TOptimal", "AirMedian", "FluidRate"]
        metrics = profiles[columns].to_numpy(dtype=float)
        candidates = rng.integers(0, size, size=(4096, extra))
        distance = (metrics[candidates].mean(axis=1) - metrics.mean(axis=0)) / metrics.std(axis=0)
        best = np.argmin(np.square(distance).sum(axis=1))
        indices = np.concatenate([indices, candidates[best]])
    return profiles.iloc[rng.permutation(indices)].reset_index(drop=True)


def plan_patient(profile, rng):
    """Turn one real profile into jittered targets and decide what delays removal.

    Outcome is "floor" (criteria met by hour 24), "inside" (met later, during the
    recording) or "beyond" (not met before the recording ends). When the air leak
    resolves before the real TOptimal, the delay is modeled as a CXR finding.
    """
    real_t = float(profile["TOptimal"])
    real_r = float(profile["ResolutionHours"])
    real_duration = float(profile["DurationHours"])
    duration = max(17.0, real_duration * np.exp(rng.normal(0, 0.04)))
    resolution = real_r
    if np.isfinite(real_r) and real_r > 8.2:
        resolution = max(8.3, real_r * np.exp(rng.normal(0, 0.05)))
    blocked = False

    if real_t <= TOPTIMAL_FLOOR_HOURS:
        t_optimal = real_t
        if np.isnan(real_r) and real_duration < TOPTIMAL_FLOOR_HOURS:
            outcome = "beyond"
            duration = min(duration, real_t - 1.0)
        else:
            outcome = "floor"
            # Real patients whose label is 24 h although the leak resolved later
            # (or never) are made consistent with their label.
            latest = min(TOPTIMAL_FLOOR_HOURS, duration) - 0.5
            resolution = min(resolution if np.isfinite(resolution) else latest, latest)
    else:
        t_optimal = max(24.5, real_t * np.exp(rng.normal(0, 0.03)))
        if np.isnan(real_r) or real_t > real_duration:
            outcome = "beyond"
            t_optimal = max(t_optimal, duration + 1.0)
            blocked = np.isfinite(real_r)
        else:
            outcome = "inside"
            duration = max(duration, t_optimal + 0.5)
            blocked = real_t > max(TOPTIMAL_FLOOR_HOURS, real_r) + 1.0
            if not blocked:
                resolution = t_optimal
    return {
        "DurationHours": duration,
        "TOptimal": t_optimal,
        "ResolutionHours": resolution,
        "Outcome": outcome,
        "CXRBlocked": blocked,
    }


def make_manifest(num_patients, reference, rng):
    profiles = reference.dropna(subset=["TOptimal"]).reset_index(drop=True)
    sampled = sample_profiles(profiles, num_patients, rng)
    rows = []
    for index, profile in sampled.iterrows():
        plan = plan_patient(profile, rng)
        day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(rng.integers(0, 147)))
        start = day + pd.Timedelta(
            hours=int(rng.choice(reference["StartHour"])),
            minutes=int(rng.integers(0, 60)),
        )
        if plan["CXRBlocked"] and plan["Outcome"] == "inside":
            # Removal waits for a clearing film, and films are taken in the morning.
            earliest = max(TOPTIMAL_FLOOR_HOURS, plan["ResolutionHours"]) + 0.5
            target = start + pd.Timedelta(hours=plan["TOptimal"])
            film = target.normalize() + pd.Timedelta(hours=6.2 + rng.normal(0, 0.5))
            options = [film + pd.Timedelta(days=shift) for shift in (-1, 0, 1, 2)]
            options = [
                option for option in options
                if (option - start).total_seconds() / 3600.0 >= earliest
            ]
            film = min(options, key=lambda option: abs(option - target)).round("min")
            plan["TOptimal"] = (film - start).total_seconds() / 3600.0
            plan["DurationHours"] = max(plan["DurationHours"], plan["TOptimal"] + 1.0)
        rows.append({
            "StudyID": f"{index + 1:03d}",
            "SurgeryStart": start,
            **plan,
            "AirMedianTarget": float(profile["AirMedian"]) * np.exp(rng.normal(0, 0.15)),
            "FluidInitial": (
                0.0 if profile["FluidInitial"] == 0
                else float(profile["FluidInitial"]) * np.exp(rng.normal(0, 0.15))
            ),
            "GapHours": 0.0,
        })
    manifest = pd.DataFrame(rows)
    # One long recording gets a multi-day gap, as in one real patient.
    long_stays = manifest.index[
        (manifest["DurationHours"] > 125) & manifest["Outcome"].eq("floor")
    ]
    if len(long_stays):
        manifest.loc[rng.choice(long_stays), "GapHours"] = 94.0
    return manifest


def make_timestamps(start, duration_hours, gap_hours, rng):
    count = int(round(duration_hours / READING_INTERVAL_HOURS)) + 1
    timestamps = pd.date_range(start=start, periods=count, freq="10min")
    keep = rng.random(count) >= READING_MISSING_PROBABILITY
    keep[[0, -1]] = True
    if gap_hours > 0:
        hours = np.arange(count) * READING_INTERVAL_HOURS
        gap_start = rng.uniform(26.0, duration_hours - gap_hours - 2.0)
        keep &= (hours < gap_start) | (hours > gap_start + gap_hours)
    return timestamps[keep]


def quiet_air(rng, hours, median):
    """Low-level leak: skewed noise that fades slowly, with stretches of exact zeros.

    The level of the non-zero readings is raised so the overall median stays on target.
    """
    n = len(hours)
    offset = 0.3
    if median < 0.05:
        off_share = rng.uniform(0.5, 0.85)
    else:
        off_share = rng.beta(0.7, 3.5) if rng.random() < 0.7 else 0.0
        off_share = min(off_share, 0.45)
    spread = rng.uniform(0.5, 1.1)
    slow = rng.uniform(0.1, 0.7)
    noise = np.sqrt(slow) * ar1(rng, n, 0.96) + np.sqrt(1 - slow) * ar1(rng, n, 0.2)
    quantile = max(0.05, (0.5 - off_share) / (1 - off_share))
    level = (median + offset) / np.exp(spread * NormalDist().inv_cdf(quantile))
    fade = np.exp(-rng.uniform(0.0, 1.6) * (hours / hours[-1] - 0.5))
    series = np.maximum(level * fade * np.exp(spread * noise) - offset, 0.0)
    series[on_off(rng, n, off_share, rng.uniform(0.5, 2.5))] = 0.0
    return series


def keep_leak_active(air, hours, until, rng):
    """Leave no 8-hour stretch at or below the threshold before hour `until`."""
    previous = 0.0
    for index in range(len(air)):
        if hours[index] > until:
            break
        following = hours[min(index + 1, len(air) - 1)]
        if air[index] > AIR_THRESHOLD:
            previous = hours[index]
        elif following - previous > 6.5 or index == 0:
            air[index] = AIR_THRESHOLD + 1.0 + truncated_lognormal(rng, 12.0, 0.8, 0.5, 120.0)
            previous = hours[index]


def make_air_leak(row, hours, rng):
    n = len(hours)
    median = row["AirMedianTarget"]
    resolution = row["ResolutionHours"]

    if np.isnan(resolution):
        slow = 0.35 * ar1(rng, n, 0.985)
        air = median * np.exp(slow - np.median(slow) + rng.normal(0, 0.07, size=n))
        settle = np.exp(-hours / rng.uniform(1.0, 5.0))
        air *= 1 + (rng.uniform(0.2, 1.5) - 1) * settle
        if median < 60:
            air *= np.exp(0.6 * ar1(rng, n, 0.7))
        keep_leak_active(air, hours, hours[-1], rng)
        return np.round(soft_cap(air, AIR_CAP), 2)

    last_high = resolution - AIR_WINDOW_HOURS
    late = resolution > TOPTIMAL_FLOOR_HOURS
    level = min(median, 12.0) * (0.6 if late else 1.0)
    air = quiet_air(rng, hours, level)

    if last_high < 0.15:
        # Leak already settled: only the first reading may be high.
        last_index = 0
        if level < 1.0 and rng.random() < 0.18:
            # Some patients never show more than a trace of leak.
            air = air / max(air.max(), 1e-9) * rng.uniform(1.0, 4.9)
            return np.round(air, 2)
        first = truncated_lognormal(rng, 4.5, 1.8, 0.0, 450.0)
        steps = np.arange(n)
        decay = first * np.exp(-steps / rng.uniform(0.3, 2.0))
        air = np.where(steps == 0, first, air + np.minimum(decay, 15.0))
    else:
        last_index = int(np.argmin(np.abs(hours - last_high)))
        peak = truncated_lognormal(
            rng, 220.0 if late else 65.0, 0.9 if late else 1.0, 32.0, 1500.0
        )
        progress = np.arange(last_index + 1) / max(last_index, 1)
        curve = rng.uniform(0.25, 0.9)
        # Real leaks fade unevenly: many readings are already below the threshold.
        end_level = truncated_lognormal(rng, 28.0 if late else 20.0, 0.6, 5.0, 90.0)
        active = peak * np.exp(np.log(end_level / peak) * progress ** curve)
        active *= np.exp(0.45 * ar1(rng, last_index + 1, 0.9))
        active *= np.exp(rng.normal(0, 0.3, size=last_index + 1))
        if rng.random() < 0.5:
            pauses = on_off(rng, last_index + 1, rng.uniform(0.05, 0.5), rng.uniform(0.3, 2.0), 0.0)
            active[pauses] *= rng.uniform(0.0, 0.3)
        if rng.random() < 0.45:
            rise = 1 - np.exp(-(hours[:last_index + 1] + 0.05) / rng.uniform(0.2, 1.0))
            active *= rise
        air[:last_index + 1] = active
        keep_leak_active(air, hours, hours[last_index], rng)
        air[last_index] = max(air[last_index], AIR_THRESHOLD + rng.uniform(1, 8))
        tail_steps = np.arange(n - last_index - 1)
        air[last_index + 1:] += rng.uniform(0, 8) * np.exp(-tail_steps / rng.uniform(1, 10))

    # Everything from the last high reading until removal is allowed stays low.
    settled = max(resolution, row["TOptimal"] if row["Outcome"] == "inside" else resolution)
    low = np.arange(n) > last_index
    over = low & (air > AIR_THRESHOLD)
    air[over] = rng.uniform(12.0, 29.9, size=int(over.sum()))

    # Later leaks: small bursts, a few sustained episodes, and rare large spikes.
    free = np.flatnonzero(hours > settled + 0.5)
    if free.size > 6:
        for _ in range(rng.poisson(free.size / 6 / 90.0)):
            center = int(rng.choice(free))
            width = int(rng.integers(1, 5))
            size = truncated_lognormal(rng, 40.0, 0.9, 5.0, 700.0)
            span = slice(center, min(center + width, n))
            air[span] += size * np.exp(-0.6 * np.arange(span.stop - span.start))
        if free.size > 60 and rng.random() < 0.14:
            length = int(free.size * rng.uniform(0.1, 0.4))
            begin = int(rng.choice(free[: free.size - length]))
            shape = np.sin(np.linspace(0, np.pi, length)) ** 0.5
            size = truncated_lognormal(rng, 80.0, 0.6, 25.0, 350.0)
            air[begin:begin + length] += (
                size * shape * np.exp(0.35 * ar1(rng, length, 0.85))
            )
        if free.size > 100 and rng.random() < 0.14:
            center = int(rng.choice(free[:-3]))
            size = rng.uniform(1200.0, 5400.0)
            air[center:center + 2] += size * np.array([1.0, rng.uniform(0.0, 0.5)])
    return np.round(soft_cap(air, AIR_CAP), 2)


def draw_fluid_rate(row, reference, rng):
    """Borrow a 24-hour output from one of the 3 most similar real patients.

    Similar means close in stay length, in air-leak level and in whether the leak resolved,
    which carries over the real link between lasting leaks and high fluid output.
    """
    distance = np.abs(np.log(reference["DurationHours"] / row["DurationHours"]))
    distance += 0.15 * np.abs(np.log1p(reference["AirMedian"]) - np.log1p(row["AirMedianTarget"]))
    unresolved = reference["ResolutionHours"].isna()
    distance = (distance + (unresolved != np.isnan(row["ResolutionHours"]))).to_numpy()
    nearest = np.argsort(distance)[:3]
    return float(reference["FluidRate"].iloc[rng.choice(nearest)]) * np.exp(rng.normal(0, 0.1))


def make_fluid_output(row, hours, reference, rng):
    """Cumulative volume built from flat runs, smooth accumulation, and rare jumps and dips."""
    n = len(hours)
    initial = row["FluidInitial"]
    rate = draw_fluid_rate(row, reference, rng)
    if rate < 1.0:
        return np.full(n, round(initial))
    total = float(soft_cap(initial + rate * row["DurationHours"] / 24.0, FLUID_CAP)) - initial

    steps = np.diff(hours) / READING_INTERVAL_HOURS
    # Patients differ a lot in how often the volume stands still, and for how long.
    idle_share = min(rng.beta(1.0, 2.5), 0.85)
    flat = on_off(rng, n - 1, idle_share, 1.3 * np.exp(rng.normal(0, 0.8)), 0.65)
    if rng.random() < 0.25:
        # Some patients have one long standstill.
        length = min(int(6 * truncated_lognormal(rng, 9.0, 0.6, 4.0, 40.0)), int(0.45 * n))
        begin = int(rng.integers(0, n - length))
        flat[begin:begin + length] = True
    # Some patients drain mostly early, others mostly late.
    tilt = np.exp(-rng.normal(0.4, 1.3) * hours[1:] / hours[-1])
    slow = 0.9 * ar1(rng, n - 1, 0.975) + 0.1 * ar1(rng, n - 1, 0.8)
    weights = tilt * np.exp(slow) * steps
    weights[flat] = 0.0
    # The real column is LOWESS-smoothed, so output starts and stops gradually.
    kernel = np.hanning(int(rng.integers(1, 8)) + 2)[1:-1]
    weights = np.convolve(weights, kernel / kernel.sum(), mode="same")[: n - 1]
    if weights.sum() == 0:
        weights[:] = steps

    extra = np.zeros(n - 1)
    for index in np.flatnonzero(rng.random(n - 1) < 0.0065):
        size = truncated_lognormal(rng, 40.0, 0.9, 8.0, 300.0)
        shape = np.hanning(int(rng.integers(2, 11)) + 2)[1:-1]
        span = slice(index, min(index + len(shape), n - 1))
        extra[span] += (size * shape / shape.sum())[: span.stop - span.start]
    if extra.sum() > 0.35 * total:
        extra *= 0.35 * total / extra.sum()
    increments = weights / weights.sum() * (total - extra.sum()) + extra

    volume = np.round(initial + np.r_[0.0, np.cumsum(increments)])
    # Real dips are rare, vary between patients, and are nearly always 1 mL.
    dip_rate = min(rng.gamma(0.7, 0.026), 0.1)
    for index in np.flatnonzero(rng.random(n - 1) < dip_rate):
        size = 1.0 if rng.random() < 0.85 else np.round(truncated_lognormal(rng, 5.0, 0.8, 2, 35))
        step = volume[index + 1] - volume[index]
        if volume[index] - size >= 0:
            volume[index + 1:] -= step + size
    return volume


def make_pressure(hours, fluid, reference, rng):
    """Smooth, slightly right-skewed AR(1) pressure, plus slow high plateaus in a few patients.

    On average pressure is a little higher while fluid is draining and drifts up slightly
    over the stay. That gives the weak real link between pressure and fluid.
    """
    n = len(hours)
    usable = reference[reference["PressureLag1"] > 0]
    source = usable.iloc[int(rng.integers(len(usable)))]
    mean = source["PressureMean"] * np.exp(rng.normal(0, 0.04))
    step_std = source["PressureStepStd"] * np.exp(rng.normal(0, 0.05))
    # Short recordings and repeated values pull measured autocorrelation down, so aim higher.
    lag = float(np.clip(source["PressureLag1"] + 0.06 + rng.normal(0, 0.02), 0.2, 0.985))
    lag_1h = float(np.clip(source["PressureLag1h"] + 0.12 + rng.normal(0, 0.03), 0.0, lag))
    # A slow drift plus a fast part reproduce the correlation at 10 minutes and at 1 hour.
    slow_lag = 0.985
    slow_share = min(lag_1h / slow_lag ** 6, 0.97)
    fast_lag = float(np.clip((lag - slow_share * slow_lag) / (1 - slow_share), 0.0, 0.9))
    noise = np.sqrt(slow_share) * ar1(rng, n, slow_lag)
    noise += np.sqrt(1 - slow_share) * ar1(rng, n, fast_lag)
    spread = step_std / np.sqrt(
        2 * (slow_share * (1 - slow_lag) + (1 - slow_share) * (1 - fast_lag))
    )
    skew = rng.uniform(0.05, 0.65)
    growth = np.exp(skew ** 2)
    shape = (np.exp(skew * noise) - np.sqrt(growth)) / np.sqrt(growth * (growth - 1))
    position = hours / hours[-1] - 0.5
    inflow = np.diff(fluid, prepend=fluid[0])
    if inflow.std() > 0:
        shape += rng.normal(0.12, 0.10) * np.clip((inflow - inflow.mean()) / inflow.std(), -2, 4)
    shape += rng.normal(0.4, 0.9) * position
    pressure = mean + spread * shape
    if hours[-1] > 60 and rng.random() < 0.15:
        length = int(n * rng.uniform(0.15, 0.4))
        begin = int(rng.integers(0, n - length))
        bump = np.sin(np.linspace(0, np.pi, length)) ** 0.7
        pressure[begin:begin + length] += (rng.uniform(3.2, 4.7) - mean) * bump
    pressure = -soft_cap(-pressure, PRESSURE_FLOOR)
    pressure = np.round(soft_cap(pressure, PRESSURE_CAP), 2)
    # The pump sometimes repeats its last value.
    held = rng.random(n) < min(rng.exponential(0.055), 0.4)
    held[0] = False
    latest = np.maximum.accumulate(np.where(held, 0, np.arange(n)))
    return pressure[latest]


def make_flow(row, reference, rng):
    timestamps = make_timestamps(row["SurgeryStart"], row["DurationHours"], row["GapHours"], rng)
    hours = (timestamps - timestamps[0]).total_seconds().to_numpy(dtype=float) / 3600.0
    fluid = make_fluid_output(row, hours, reference, rng)
    return pd.DataFrame({
        "StudyID": row["StudyID"],
        "Timestamp": timestamps,
        "MeasuredPleuralPressure": make_pressure(hours, fluid, reference, rng),
        "AirLeakFlow": make_air_leak(row, hours, rng),
        "LOWESSFluidOutput": fluid,
    })


def film_times(row, rng):
    """One early film, then near-daily morning films that can continue after the recording."""
    start = row["SurgeryStart"]
    end = start + pd.Timedelta(hours=row["DurationHours"])
    early = rng.normal(-4.4, 0.5) if rng.random() < 0.85 else rng.uniform(0.3, 1.5)
    times = [start + pd.Timedelta(hours=early)]
    follow_up_days = int(rng.geometric(0.4)) if rng.random() < 0.45 else 0
    day = start.normalize() + pd.Timedelta(days=1)
    first_morning = True
    while day <= end + pd.Timedelta(days=follow_up_days):
        if first_morning or rng.random() < 0.85:
            hour = rng.normal(6.2, 0.4) if rng.random() < 0.75 else rng.uniform(7.5, 15.0)
            times.append(day + pd.Timedelta(hours=hour))
        first_morning = False
        if rng.random() < 0.06:
            times.append(day + pd.Timedelta(hours=rng.uniform(11.0, 17.0)))
        day += pd.Timedelta(days=1)
    if follow_up_days == 0:
        times = [time for time in times if time <= end]
    return sorted({time.round("min") for time in times})


def make_cxr(row, rng):
    """Grades persist between films. T/TH findings appear only while removal is delayed.

    In the real sample the patients with T/TH after the first film are the long stays.
    """
    times = film_times(row, rng)
    clearing = None
    if row["CXRBlocked"] and row["Outcome"] == "inside":
        clearing = (row["SurgeryStart"] + pd.Timedelta(hours=row["TOptimal"])).round("min")
        times = sorted({
            time for time in times if abs(time - clearing) > pd.Timedelta(hours=8)
        } | {times[0], clearing})
    unresolved = np.isnan(row["ResolutionHours"]) and row["DurationHours"] > 48

    effusion = "O" if rng.random() < 0.02 else "Z"
    pneumothorax = "O" if rng.random() < 0.65 else "Z"
    emphysema = "O" if rng.random() < 0.35 else "Z"
    blocking_finding = rng.choice(["PneumothoraxSize", "SubcuEmphysema"], p=[0.35, 0.65])
    severe = rng.choice(["T", "TH"], p=[0.4, 0.6])
    rows = []
    for index, time in enumerate(times):
        if index:
            # Real effusions are rare, appear late and clear again.
            effusion = "O" if rng.random() < (0.6 if effusion == "O" else 0.025) else "Z"
            pneumothorax = rng.choice(["Z", "O"], p=[0.45, 0.55]) if rng.random() < 0.4 else pneumothorax
            emphysema = rng.choice(["Z", "O"], p=[0.65, 0.35]) if rng.random() < 0.3 else emphysema
            severe = rng.choice(["T", "TH"], p=[0.3, 0.7]) if rng.random() < 0.2 else severe
        film = {
            "StudyID": row["StudyID"],
            "EventDate": time,
            "Effusion": effusion,
            "PneumothoraxSize": pneumothorax,
            "SubcuEmphysema": emphysema,
        }
        if row["CXRBlocked"] and (clearing is None or time < clearing):
            film[blocking_finding] = severe
        elif unresolved and index >= 2:
            film["SubcuEmphysema"] = severe
        rows.append(film)
    return pd.DataFrame(rows)


def generate_patient(row, reference, rng):
    """Draw signals until the removal rule, run on them, agrees with the planned outcome.

    Body weight is drawn with the signals, so weight and fluid output agree with the label.
    Returns the flow table, the CXR table, the stored TOptimal, sex and weight. When the criteria
    are met inside the recording, a TOptimal above 24 h is the value the rule computes.
    """
    for _ in range(MAX_ATTEMPTS):
        flow = make_flow(row, reference, rng)
        if flow["LOWESSFluidOutput"].diff().max() > FLUID_MAX_STEP:
            continue
        resolution = first_air_resolution_time(flow)
        planned = row["ResolutionHours"]
        if np.isnan(planned) != np.isnan(resolution):
            continue
        if np.isfinite(planned) and abs(resolution - planned) > 0.5:
            continue
        cxr = make_cxr(row, rng)
        sex, weight = draw_weight(rng)
        computed = compute_toptimal(flow, cxr, kg=weight)
        if row["Outcome"] == "beyond" and np.isnan(computed):
            return flow, cxr, row["TOptimal"], sex, weight
        if row["Outcome"] == "floor" and computed == TOPTIMAL_FLOOR_HOURS:
            return flow, cxr, row["TOptimal"], sex, weight
        if row["Outcome"] == "inside" and abs(computed - row["TOptimal"]) <= 0.5:
            return flow, cxr, computed, sex, weight
    raise RuntimeError(f"No consistent draw for patient {row['StudyID']}: {dict(row)}")


# Label each patient as mild, moderate, or severe using early post-surgery flow behavior.
def classify_patient_profile(patient_flow, start_time):
    window = patient_flow[
        (patient_flow["Timestamp"] >= start_time) &
        (patient_flow["Timestamp"] < start_time + pd.Timedelta(hours=24))
    ]

    if window.empty:
        return "UNKNOWN"

    avg_air = window["AirLeakFlow"].mean()
    fluid_vals = window["LOWESSFluidOutput"]
    # Fluid is cumulative now, so "rate" has to come from the increase across
    # the window, not the raw value.
    avg_fluid_rate = (fluid_vals.max() - fluid_vals.min()) / 24.0 if len(fluid_vals) else 0.0

    if avg_air > 50.0 and avg_fluid_rate > 15.0:
        return "SEVERE"
    if avg_air > 50.0 or avg_fluid_rate > 15.0:
        return "MODERATE"
    return "MILD"


# Check whether the most recent chest X-ray supports removal at a given time.
def validate_cxr_for_removal(patient_cxr, removal_time):
    if patient_cxr.empty:
        return True

    patient_cxr = patient_cxr.copy()
    patient_cxr["EventDate"] = pd.to_datetime(patient_cxr["EventDate"])
    before = patient_cxr[patient_cxr["EventDate"] <= removal_time]

    if before.empty:
        return True

    grade_map = {"Z": 0, "O": 1, "T": 2, "TH": 3}
    latest = before.iloc[-1]
    return (
        grade_map.get(latest["Effusion"], 2) <= 1 and
        grade_map.get(latest["PneumothoraxSize"], 2) <= 1 and
        grade_map.get(latest["SubcuEmphysema"], 2) <= 1
    )


# Return a base probability of removal at a given postoperative hour.
def hourly_removal_probability(hour):
    if hour < 12:
        return 0.0
    if hour < 24:
        return 0.55
    if hour < 48:
        return 0.72
    if hour < 96:
        return 0.85
    if hour < 168:
        return 0.92
    return 0.75


# Summarize recent flow data into the metrics used for the removal criteria.
def recent_flow_metrics(patient_flow, start_time, hour_end, fluid_limit):
    recent = patient_flow[patient_flow["Timestamp"] <= hour_end]
    window = recent[recent["Timestamp"] > hour_end - pd.Timedelta(hours=AIR_WINDOW_HOURS)]
    if window.empty:
        return None
    span = min(24.0, (hour_end - start_time).total_seconds() / 3600.0)
    day = recent[recent["Timestamp"] >= hour_end - pd.Timedelta(hours=span)]
    fluid_24h = (
        day["LOWESSFluidOutput"].iloc[-1] - day["LOWESSFluidOutput"].iloc[0]
    ) * 24.0 / span
    air_max = window["AirLeakFlow"].max()
    return {
        "AirLeakFlow_Max_8h": air_max,
        "FluidOutput_Rate_24h": fluid_24h,
        "PressureMean_8h": window["MeasuredPleuralPressure"].mean(),
        "MeetsFlowCriteria": bool(air_max <= AIR_THRESHOLD and fluid_24h <= fluid_limit),
    }


# Apply the removal rule every hour. RemovalProbability is descriptive and decides nothing.
def predict_removals_hourly(flow, cxr_data, manifest_data):
    records = []
    hourly = []
    for _, patient in manifest_data.iterrows():
        study_id = patient["StudyID"]
        start_time = patient["SurgeryStart"]
        patient_flow = flow[flow["StudyID"] == study_id]
        patient_cxr = cxr_data[cxr_data["StudyID"] == study_id]
        profile = classify_patient_profile(patient_flow, start_time)
        fluid_limit = FLUID_LIMIT_PER_KG * patient["WeightKg"]
        removal_hour = None

        for hour in range(1, int(patient["DurationHours"]) + 1):
            hour_end = start_time + pd.Timedelta(hours=hour)
            metrics = recent_flow_metrics(patient_flow, start_time, hour_end, fluid_limit)
            if metrics is None:
                continue
            cxr_valid = validate_cxr_for_removal(patient_cxr, hour_end)
            removable = (
                removal_hour is None
                and hour >= patient["TOptimal"]
                and metrics["MeetsFlowCriteria"]
                and cxr_valid
            )
            if removable:
                removal_hour = hour
            hourly.append({
                "StudyID": study_id,
                "Hour": hour,
                "Timestamp": hour_end,
                **metrics,
                "CXRValid": cxr_valid,
                "RemovalProbability": hourly_removal_probability(hour),
                "RemovalDecision": removable,
                "Profile": profile,
            })

        removed = removal_hour is not None
        records.append({
            "StudyID": study_id,
            "SurgeryStart": start_time,
            "DurationHours": patient["DurationHours"],
            "Profile": profile,
            "WeightKg": patient["WeightKg"],
            "FluidLimit_24h": fluid_limit,
            "RemovalTime": start_time + pd.Timedelta(hours=removal_hour) if removed else None,
            "HoursUntilRemoval": removal_hour,
            "Removed": removed,
            "RemovalProbability": hourly_removal_probability(removal_hour) if removed else 0.0,
            "TOptimal": patient["TOptimal"],
        })
    return pd.DataFrame(records), pd.DataFrame(hourly)


# Add hours-since-surgery to a dataframe based on each patient's surgery start time.
def add_time_since_surgery(dataframe, manifest_data, timestamp_column):
    result = dataframe.copy()
    result = result.merge(manifest_data[["StudyID", "SurgeryStart"]], on="StudyID", how="left")
    result[timestamp_column] = pd.to_datetime(result[timestamp_column])
    result["SurgeryStart"] = pd.to_datetime(result["SurgeryStart"])
    result["HoursSinceSurgery"] = (result[timestamp_column] - result["SurgeryStart"]).dt.total_seconds() / 3600.0
    return result.drop(columns=["SurgeryStart"])


# Summarize hourly feature averages and variability for removed versus non-removed groups.
def build_hourly_feature_summary(flow_with_time, removal_predictions):
    feature_cols = ["AirLeakFlow", "LOWESSFluidOutput", "MeasuredPleuralPressure"]
    summary_input = flow_with_time.merge(
        removal_predictions[["StudyID", "Removed"]], on="StudyID", how="left"
    )
    summary_input = summary_input.copy()
    summary_input["Hour"] = np.floor(summary_input["HoursSinceSurgery"]).astype(int)
    summary_input["Group"] = np.where(summary_input["Removed"], "Removed", "NotRemoved")
    long_summary = summary_input.melt(
        id_vars=["Hour", "Group"],
        value_vars=feature_cols,
        var_name="Feature",
        value_name="Value",
    )
    summary_stats = (
        long_summary.groupby(["Hour", "Feature", "Group"], as_index=False)["Value"]
        .agg(Mean="mean", Std="std")
    )
    return round_numeric_columns(summary_stats)


# Save the flow table in a tab-separated format for downstream use.
def save_flow_table(flow, filename="flow_pump_events.tab"):
    flow = round_numeric_columns(flow)
    flow.to_csv(filename, sep="\t", index=False)


def generate_cohort(num_patients, reference, rng):
    """Generate every patient. Returns the flow table, the CXR table and one row per patient."""
    manifest = make_manifest(num_patients, reference, rng)
    draws = [generate_patient(row, reference, rng) for _, row in manifest.iterrows()]
    flows, films, labels, sexes, weights = zip(*draws)
    manifest = manifest.assign(TOptimal=labels, Sex=sexes, WeightKg=weights)
    return pd.concat(flows, ignore_index=True), pd.concat(films, ignore_index=True), manifest


# Generate the cohort and write every table to output_dir.
def export_csv_outputs(num_patients=DEFAULT_PATIENTS, output_dir=DEFAULT_OUTPUT_DIR,
                       seed=DEFAULT_SEED, real_dir=DEFAULT_REAL_DIR):
    if num_patients < 1:
        raise ValueError("num_patients must be at least 1")
    rng = np.random.default_rng(seed)
    output_path = Path(output_dir)
    removal_path = output_path / "removal"
    removal_path.mkdir(parents=True, exist_ok=True)

    flow, cxr, manifest = generate_cohort(num_patients, load_reference(real_dir), rng)

    removal_predictions, hourly_removals = predict_removals_hourly(flow, cxr, manifest)
    summary = build_hourly_feature_summary(
        add_time_since_surgery(flow, manifest, "Timestamp"), removal_predictions
    )

    save_flow_table(
        flow.assign(Timestamp=flow["Timestamp"].dt.strftime("%Y-%m-%d %H:%M")),
        output_path / "flow_pump_events.tab",
    )
    cxr.assign(EventDate=cxr["EventDate"].dt.strftime("%Y-%m-%d %H:%M")).to_csv(
        output_path / "cxr_events.tab", sep="\t", index=False
    )
    round_numeric_columns(manifest[["StudyID", "TOptimal"]]).to_csv(
        output_path / "ct_removal_time.tab", sep="\t", index=False
    )
    manifest[["StudyID", "Sex", "WeightKg"]].to_csv(
        output_path / "patient_weights.tab", sep="\t", index=False
    )
    round_numeric_columns(removal_predictions).to_csv(
        removal_path / "removal_predictions.csv", index=False
    )
    round_numeric_columns(hourly_removals).to_csv(
        removal_path / "hourly_removal_decisions.csv", index=False
    )
    summary.to_csv(removal_path / "hourly_feature_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic chest tube data.")
    parser.add_argument("--patients", type=int, default=DEFAULT_PATIENTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    export_csv_outputs(num_patients=args.patients, output_dir=args.output_dir, seed=args.seed)
    print(f"done (seed={args.seed})")


if __name__ == "__main__":
    main()
