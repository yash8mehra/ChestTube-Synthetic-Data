import numpy as np
import pandas as pd
from pathlib import Path

GRADES = ["Z", "O", "T", "TH"]
DEFAULT_SEED = 20240601

# Grade probabilities per finding, calibrated to the real sample's skew toward
# low-severity readings (Effusion in particular is ~94% "Z" in the real data).
GRADE_PROBS = {
    "Effusion": [0.90, 0.08, 0.015, 0.005],
    "PneumothoraxSize": [0.35, 0.55, 0.05, 0.05],
    "SubcuEmphysema": [0.35, 0.28, 0.12, 0.25],
}
GRADE_ORDER = ["Z", "O", "T", "TH"]
STAY_PROB = {
    "Effusion": 0.95,
    "PneumothoraxSize": 0.78,
    "SubcuEmphysema": 0.78,
}
READING_INTERVAL_HOURS = 1 / 6
READING_MISSING_PROBABILITY = 0.03
AIR_MEDIAN_TAIL_QUANTILE = 0.95
TARGET_JITTER_FRACTION = 0.05
SEVERITY_DURATION_CORRELATION = 0.3
FLUID_SEVERITY_POWER = 1.5
FLUID_SEVERITY_SCALE = 1.21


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

def load_real_duration_targets(reference_dir=None):
    if reference_dir is None:
        reference_dir = Path(__file__).resolve().parent.parent / "original_patient_statistics"
    reference_dir = Path(reference_dir)
    flow = pd.read_csv(
        reference_dir / "flow_pump_events.tab",
        sep="\t",
        dtype={"StudyID": str},
        parse_dates=["Timestamp"],
    )
    ct = pd.read_csv(
        reference_dir / "ct_removal_time.tab",
        sep="\t",
        dtype={"StudyID": str},
    )
    duration = (
        flow.groupby("StudyID")["Timestamp"]
        .agg(["min", "max"])
        .assign(DurationHours=lambda rows: (rows["max"] - rows["min"]).dt.total_seconds() / 3600)
    )
    targets = duration[["DurationHours"]].join(
        ct.set_index("StudyID")[["TOptimal"]],
        how="inner",
    )
    targets["TOptimal"] = pd.to_numeric(targets["TOptimal"], errors="raise")
    targets["DurationGap"] = targets["DurationHours"] - targets["TOptimal"]
    targets = targets.dropna()
    if targets.empty or not np.isfinite(targets.to_numpy(dtype=float)).all():
        raise ValueError(f"No finite matching patient data in {reference_dir}")
    return targets


def load_real_air_median_distribution(reference_dir=None):
    if reference_dir is None:
        reference_dir = Path(__file__).resolve().parent.parent / "original_patient_statistics"
    flow = pd.read_csv(
        Path(reference_dir) / "flow_pump_events.tab",
        sep="\t",
        dtype={"StudyID": str},
    )
    medians = flow.groupby("StudyID")["AirLeakFlow"].median().to_numpy(dtype=float)
    positive = medians[medians > 0]
    if positive.size < 2:
        raise ValueError(f"Insufficient positive air-leak patient medians in {reference_dir}")

    threshold = np.quantile(positive, AIR_MEDIAN_TAIL_QUANTILE)
    body = positive[positive <= threshold]
    tail = positive[positive > threshold]

    def lognormal_parameters(values):
        log_values = np.log(values)
        return float(log_values.mean()), max(float(log_values.std()), 0.1)

    body_parameters = lognormal_parameters(body)
    tail_parameters = lognormal_parameters(tail) if tail.size >= 2 else body_parameters
    tail_share = (1 - np.mean(medians <= 0)) * tail.size / positive.size
    return {
        "zero_probability": float(np.mean(medians <= 0)),
        "tail_probability": float(tail_share),
        "body_parameters": body_parameters,
        "tail_parameters": tail_parameters,
    }


def sample_air_median_targets(sample_size, distribution):
    draws = (np.arange(sample_size) + np.random.random(sample_size)) / sample_size
    np.random.shuffle(draws)
    targets = np.zeros(sample_size)
    zero_probability = distribution["zero_probability"]
    tail_probability = distribution["tail_probability"]
    body_mask = draws >= zero_probability + tail_probability
    tail_mask = (draws >= zero_probability) & ~body_mask

    if np.any(body_mask):
        targets[body_mask] = np.random.lognormal(
            *distribution["body_parameters"],
            size=int(body_mask.sum()),
        )
    if np.any(tail_mask):
        targets[tail_mask] = np.random.lognormal(
            *distribution["tail_parameters"],
            size=int(tail_mask.sum()),
        )
    return targets


def resample_patient_targets(targets, sample_size):
    patient_count = len(targets)
    if patient_count == 0:
        raise ValueError("Cannot sample from an empty patient reference")
    if sample_size <= patient_count:
        indices = np.random.choice(patient_count, size=sample_size, replace=False)
    else:
        # Include every reference patient once, then balance the extra draws.
        full_samples, remainder = divmod(sample_size, patient_count)
        indices = np.tile(np.arange(patient_count), full_samples)
        if remainder:
            metrics = targets[["DurationHours", "TOptimal", "DurationGap"]].to_numpy(dtype=float)
            target_means = metrics.mean(axis=0)
            scales = metrics.std(axis=0)
            scales[scales == 0] = 1
            candidates = np.random.choice(
                patient_count,
                size=(2048, remainder),
                replace=True,
            )
            candidate_means = metrics[candidates].mean(axis=1)
            scores = np.square((candidate_means - target_means) / scales).sum(axis=1)
            indices = np.concatenate([indices, candidates[np.argmin(scores)]])
    return np.random.permutation(indices)


# Create synthetic durations from the real difference between recording end
# and TOptimal, retaining negative gaps and enforcing a 17-hour minimum stay.
def make_manifest(num_patients=None, duration_targets=None):
    if num_patients is None:
        num_patients = 100
    if num_patients < 1:
        raise ValueError("num_patients must be at least 1")

    study_ids = [f"{i:03d}" for i in range(1, num_patients + 1)]
    all_possible_starts = pd.date_range("2026-01-01", "2026-05-28", freq="h")
    surgery_starts = np.random.choice(all_possible_starts, size=num_patients)
    surgery_starts = pd.Series(surgery_starts).reset_index(drop=True)
    surgery_type = np.random.choice(["VATS", "Open"], size=num_patients, p=[0.7, 0.3])

    if duration_targets is None:
        duration_targets = load_real_duration_targets()
    if duration_targets.empty:
        raise ValueError("duration_targets must contain at least one patient")
    sampled = duration_targets.iloc[resample_patient_targets(duration_targets, num_patients)]
    t_jitter = np.random.normal(
        0,
        max(duration_targets["TOptimal"].std() * TARGET_JITTER_FRACTION, 0.1),
        size=num_patients,
    )
    gap_jitter = np.random.normal(
        0,
        max(duration_targets["DurationGap"].std() * TARGET_JITTER_FRACTION, 0.1),
        size=num_patients,
    )
    t_jitter -= t_jitter.mean()
    gap_jitter -= gap_jitter.mean()
    t_optimal = np.maximum(
        0,
        np.rint(sampled["TOptimal"].to_numpy(dtype=float) + t_jitter),
    ).astype(int)
    sampled_gaps = sampled["DurationGap"].to_numpy(dtype=float) + gap_jitter
    observed_duration = np.maximum(17.0, t_optimal + sampled_gaps)
    duration_hours = observed_duration + READING_INTERVAL_HOURS
    air_distribution = load_real_air_median_distribution()
    air_median_targets = sample_air_median_targets(num_patients, air_distribution)
    duration_ranks = pd.Series(observed_duration).rank(method="first").to_numpy(dtype=float)
    duration_scores = duration_ranks - duration_ranks.mean()
    duration_scores /= max(duration_scores.std(), 1.0)
    severity_scores = (
        SEVERITY_DURATION_CORRELATION * duration_scores
        + np.sqrt(1 - SEVERITY_DURATION_CORRELATION**2)
        * np.random.normal(size=num_patients)
    )
    air_median_targets = np.sort(air_median_targets)[np.argsort(severity_scores)]
    severity_factors = (
        1 + np.log1p(air_median_targets / 10)
    ) ** FLUID_SEVERITY_POWER
    # Normalize for the extra exposure and cumulative fluid in longer stays.
    severity_factors /= np.average(severity_factors, weights=duration_hours**2)
    severity_factors *= FLUID_SEVERITY_SCALE

    return pd.DataFrame({
        "StudyID": study_ids,
        "SurgeryStart": surgery_starts,
        "DurationHours": duration_hours,
        "SurgeryType": surgery_type,
        "TOptimal": t_optimal,
        "AirLeakMedianTarget": air_median_targets,
        "SeverityFactor": severity_factors,
    })


# Generate daily chest X-ray events with persistent grades.
def next_grade(current, stay_prob, grade_probabilities):
    probabilities = np.asarray(grade_probabilities, dtype=float)
    index = GRADE_ORDER.index(current)
    neighbor_indices = [
        neighbor
        for neighbor in (index - 1, index + 1)
        if 0 <= neighbor < len(GRADE_ORDER)
    ]
    # Keep the initial grade mix stationary while matching aggregate persistence.
    edge_total = sum(
        min(probabilities[position], probabilities[position + 1])
        for position in range(len(probabilities) - 1)
    )
    transition_scale = (1 - stay_prob) / (2 * edge_total)
    transition_probabilities = [
        transition_scale * min(probabilities[index], probabilities[neighbor]) / probabilities[index]
        for neighbor in neighbor_indices
    ]
    move_probability = sum(transition_probabilities)
    if np.random.random() >= move_probability:
        return current
    selected = np.random.choice(
        len(neighbor_indices),
        p=np.asarray(transition_probabilities) / move_probability,
    )
    return GRADE_ORDER[neighbor_indices[selected]]


def cxr_times(flow_start, end):
    current = flow_start - pd.Timedelta(hours=np.random.normal(4.4, 1.0))
    times = [current]
    while True:
        if np.random.random() < 0.2:
            next_time = current + pd.Timedelta(hours=np.random.uniform(40, 110))
        else:
            late_film = np.random.random() < 0.3
            offset = pd.Timedelta(hours=4.5) + (
                pd.Timedelta(hours=np.random.uniform(3, 6))
                if late_film
                else pd.Timedelta(minutes=np.random.uniform(0, 40))
            )
            next_time = current.normalize() + offset
            if next_time - current < pd.Timedelta(hours=8):
                next_time += pd.Timedelta(days=1)
        if next_time > end:
            break
        times.append(next_time)
        current = next_time
        if np.random.random() < 0.12:
            extra_film = current + pd.Timedelta(hours=np.random.uniform(0.4, 8))
            if extra_film < end:
                times.append(extra_film)
    return sorted({event_time.round("min") for event_time in times})


def generate_cxr(manifest_data, coverage=1.0):
    if not 0 <= coverage <= 1:
        raise ValueError("coverage must be between 0 and 1")
    all_cxr = []

    for _, row in manifest_data.iterrows():
        if np.random.random() > coverage:
            continue
        studyid = row["StudyID"]
        start = row["SurgeryStart"]
        end = start + pd.Timedelta(
            hours=max(row["DurationHours"] - READING_INTERVAL_HOURS, 0)
        )

        rows = []
        grades = {
            name: np.random.choice(GRADE_ORDER, p=GRADE_PROBS[name])
            for name in STAY_PROB
        }
        for event_time in cxr_times(start, end):
            rows.append({
                "StudyID": studyid,
                "EventDate": event_time,
                **grades,
            })
            grades = {
                name: next_grade(grade, STAY_PROB[name], GRADE_PROBS[name])
                for name, grade in grades.items()
            }

        if rows:
            all_cxr.extend(rows)

    cxr = pd.DataFrame(
        all_cxr,
        columns=["StudyID", "EventDate", "Effusion", "PneumothoraxSize", "SubcuEmphysema"],
    )
    cxr = cxr.sort_values(by=["StudyID", "EventDate"])
    cxr["EventDate"] = cxr["EventDate"].dt.strftime("%Y-%m-%d %H:%M")
    return cxr


# Produce the full synthetic dataset for the study: patient metadata and imaging timing.
def generate_synthetic_data(num_patients=None):
    manifest_data = make_manifest(num_patients)
    cxr_data = generate_cxr(manifest_data)
    return manifest_data, cxr_data


# Build the timestamp grid using an exclusive end. The manifest includes one
# extra reading interval so the observed first-to-last span matches the target.
def make_timestamps(start, duration_hours):
    end = start + pd.Timedelta(hours=duration_hours)
    return pd.date_range(start=start, end=end - pd.Timedelta(minutes=10), freq="10min")


def sample_segment_rates(n, air_median_target=None, severity_factor=1.0):
    air_base = np.zeros(n)
    fluid_base = np.zeros(n)
    readings_per_hour = 6

    # Redesign patient-level distribution to span very low to very high
    # Use mixture of lognormals to create the full range
    patient_type = np.random.choice(
        ['very_low', 'low', 'moderate', 'high', 'very_high'],
        p=[0.15, 0.15, 0.50, 0.15, 0.05]
    )
    is_minimal_output = np.random.random() < 0.10
    very_low_sparse_mode = (
        air_median_target is None
        and patient_type == "very_low"
        and np.random.random() < 0.40
    )

    # Set baseline parameters based on patient type
    if patient_type == 'very_low':
        mean_log = np.log(8)
        sigma_log = 0.7
        clip_min = 0.5
        clip_max = 25
    elif patient_type == 'low':
        mean_log = np.log(45)
        sigma_log = 0.6
        clip_min = 2
        clip_max = 120
    elif patient_type == 'moderate':
        mean_log = np.log(300)
        sigma_log = 0.6
        clip_min = 30
        clip_max = 600
    elif patient_type == 'high':
        mean_log = np.log(650)
        sigma_log = 0.5
        clip_min = 200
        clip_max = 1500
    else:  # very_high
        mean_log = np.log(1200)
        sigma_log = 0.5
        clip_min = 500
        clip_max = 3500

    if very_low_sparse_mode:
        air_base[:] = 0.0
        burst_count = np.random.randint(2, 7)
        for _ in range(burst_count):
            max_start = max(0, n - 20)
            burst_start = np.random.randint(0, max_start + 1)
            burst_len = np.random.randint(5, min(20, n - burst_start) + 1)
            burst_end = min(burst_start + burst_len, n)
            air_base[burst_start:burst_end] = np.random.uniform(0.5, 15.0)
    else:
        initial_air = np.random.lognormal(mean=mean_log, sigma=sigma_log)
        initial_air = np.clip(initial_air, clip_min, clip_max)

        initial_air *= np.random.lognormal(mean=np.log(0.55), sigma=0.2)
        pattern = np.random.choice(["declining", "stable", "rising"], p=[0.75, 0.20, 0.05])

        if pattern == "declining":
            final_ratio = np.random.uniform(0.0001, 0.04)
        elif pattern == "rising":
            final_ratio = np.random.uniform(1.1, 1.8)
        else:
            final_ratio = np.random.uniform(0.4, 0.8)

        progress = np.linspace(0, 1, n)
        trend = initial_air * np.exp(np.log(final_ratio) * progress ** 1.3)
        trend += np.sin(np.pi * progress) * np.random.uniform(75, 97)

        # Add occasional plateau/reversal segments so the trend isn't a clean,
        # deterministic exponential curve -- real patients wander, plateau, and
        # sometimes temporarily reverse direction rather than smoothly tracking
        # toward a target.
        num_wobbles = np.random.randint(2, 5)
        for _ in range(num_wobbles):
            wobble_start = np.random.randint(0, max(n - 20, 1))
            wobble_len = np.random.randint(10, min(60, n - wobble_start) + 1)
            wobble_strength = np.random.uniform(-0.15, 0.15)
            trend[wobble_start:wobble_start + wobble_len] *= np.exp(wobble_strength)

        # Add correlated noise so the trace moves up and down like the real data
        # instead of jumping between unrelated flat segments. Increased from
        # 0.035 -- the old value let the clean exponential curve dominate the
        # shape, with noise only adding light texture on top of it.
        smooth_noise = np.cumsum(np.random.normal(0, 0.012, size=n))
        smooth_noise = smooth_noise - smooth_noise.mean()
        trend = trend * np.exp(smooth_noise)

        air_base[:] = np.clip(trend, 0, 3500)

    if air_median_target is not None:
        if air_median_target <= 0:
            air_base.fill(0)
        else:
            base_median = np.median(air_base)
            if base_median <= 0:
                raise ValueError("Positive air-leak targets require a positive baseline")
            air_base *= air_median_target / base_median
            np.clip(air_base, 0, 6000, out=air_base)

    # Fluid output keeps its original recovery pattern.
    i = 0
    while i < n:
        seg_end = min(
            i + np.random.randint(readings_per_hour, 2 * readings_per_hour + 1),
            n
        )
        elapsed_hours = i / readings_per_hour

        if is_minimal_output:
            fluid_base[i:seg_end] = np.random.uniform(0.0, 0.05)
        elif elapsed_hours < 2:
            fluid_base[i:seg_end] = np.random.uniform(4.0, 11.0)
        elif elapsed_hours < 8:
            fluid_base[i:seg_end] = np.random.uniform(0.8, 2.5)
        else:
            fluid_base[i:seg_end] = np.random.uniform(0.85, 1.4)

        i = seg_end

    if not is_minimal_output:
        progress = np.linspace(0, 1, n)
        late_rise = np.clip((progress - 0.8) / 0.2, 0, 1)
        fluid_base += late_rise * np.random.uniform(1.5, 2.5)

    fluid_base *= severity_factor
    return air_base, fluid_base


# Convert the air-leak baseline into readings with restrained noise and sparse spikes.
def make_air_leak(air_base):
    n = len(air_base)

    noise_scale = np.maximum(0.1, air_base * 0.12)
    air_leak = air_base + np.random.normal(0, noise_scale, size=n)
    air_leak = np.clip(air_leak, 0, 6000)

    spike_mask = np.zeros(n, dtype=bool)
    if n >= 60:
        num_spikes = np.random.randint(0, 5)
        min_gap = np.random.randint(20, 100)
        possible = np.arange(6, n - 6)
        np.random.shuffle(possible)
        spike_indices = []
        for idx in possible:
            if all(abs(idx - previous) >= min_gap for previous in spike_indices):
                spike_indices.append(idx)
                if len(spike_indices) >= num_spikes:
                    break
        spike_mask[spike_indices] = True

    if np.any(spike_mask):
        spike_multiplier = np.random.uniform(1.5, 2.4, size=spike_mask.sum())
        air_leak[spike_mask] *= spike_multiplier

    return np.clip(np.round(air_leak, 3), 0, 6000)




# Create cumulative fluid output with local, one-time dips rather than a
# permanently compounding baseline shift. The overall trend remains upward,
# but the real data includes short decreases due to measurement noise and
# smoothing artifacts. Real dips are rare (~1.5% of readings) and usually
# tiny (median magnitude of 1), with only occasional larger drops (up to
# ~30-35 at the extreme) -- a flat uniform(3, 35) on every dip was both too
# frequent and too large, which forced early-series values (where the
# cumulative total is still small) down to 0 far more often than the real
# data shows.
def make_fluid_output(fluid_base):
    initial_volume = np.random.lognormal(
        mean=np.log(12.8) - 1.15**2 / 2,
        sigma=1.15,
    )
    if np.all(fluid_base <= 0.05):
        return np.full_like(fluid_base, initial_volume, dtype=float)

    # Add patient-specific scaling factor to create more variability
    # Some patients produce much more fluid than others
    patient_scaling = np.random.lognormal(mean=-0.4**2 / 2, sigma=0.4)
    # Clip to reasonable range - some low, some high
    patient_scaling = np.clip(patient_scaling, 0.2, 3.0)
    
    noise = np.random.normal(0, fluid_base * 0.5 + 0.2, size=fluid_base.shape)
    incremental_flow = np.clip(fluid_base + noise, 0.0, None)
    
    # Apply patient scaling to create population variability
    incremental_flow = incremental_flow * patient_scaling
    
    cumulative_flow = initial_volume + np.cumsum(incremental_flow)

    measurement_sigma = np.random.lognormal(
        np.log(0.65) - 0.5 * 0.8**2,
        0.8,
    )
    measurement_noise = np.random.normal(0, measurement_sigma, size=len(cumulative_flow))
    if len(measurement_noise) > 1:
        measurement_noise[1:] -= measurement_noise[1:].mean()
    measurement_noise[0] = 0
    cumulative_flow += measurement_noise

    # Dip mechanism (keep the existing improved version)
    dip_probability = np.random.beta(1.5, 98.5)
    dip_mask = np.random.random(cumulative_flow.shape) < dip_probability
    if np.any(dip_mask):
        dip_idx = np.flatnonzero(dip_mask)
        for idx in dip_idx:
            if np.random.random() < 0.55:
                local_drop = 1.0
            else:
                local_drop = np.random.uniform(2.0, 34.0)
            cumulative_flow[idx] = cumulative_flow[idx] - local_drop

    return np.clip(np.round(cumulative_flow, 0), 0, 5000)


def make_pressure(n):
    baseline = np.random.normal(1.12, 0.4)
    pressure = np.full(n, baseline, dtype=float)

    if n > 1:
        for _ in range(np.random.randint(1, 3)):
            change_start = np.random.randint(1, n)
            pressure[change_start:] += np.random.normal(0, 0.35)

        noise_sigma = np.random.lognormal(np.log(0.083) - 0.5 * 0.4**2, 0.4)
        pressure += np.random.normal(0, noise_sigma, size=n)

        for _ in range(np.random.poisson(0.6)):
            spike_start = np.random.randint(0, n)
            spike_length = np.random.randint(1, min(4, n - spike_start) + 1)
            direction = 1 if np.random.random() < 0.8 else -1
            pressure[spike_start:spike_start + spike_length] += (
                direction * np.random.uniform(0.4, 1.0)
            )

        if np.random.random() < 0.4:
            late_start = np.random.randint(max(1, int(n * 0.6)), n)
            pressure[late_start:] += np.random.uniform(0.55, 1.1)

        pressure += baseline - pressure.mean()

    return np.clip(np.round(pressure, 3), 0.5, 5.5)


# Produce one patient's full chest tube flow time series from the study metadata.
def generate_flow(row):
    studyid = row["StudyID"]
    start = row["SurgeryStart"]
    duration = row["DurationHours"]

    timestamps = make_timestamps(start, duration)
    if len(timestamps) > 2:
        retained = np.random.random(len(timestamps) - 2) >= READING_MISSING_PROBABILITY
        timestamps = timestamps[np.r_[True, retained, True]]
    n = len(timestamps)

    air_base, fluid_base = sample_segment_rates(
        n,
        air_median_target=row.get("AirLeakMedianTarget"),
        severity_factor=row.get("SeverityFactor", 1.0),
    )
    air_leak = make_air_leak(air_base)
    fluid_output = make_fluid_output(fluid_base)
    pleural_pressure = make_pressure(n)

    return pd.DataFrame({
        "StudyID": studyid,
        "Timestamp": timestamps,
        "MeasuredPleuralPressure": pleural_pressure,
        "AirLeakFlow": air_leak,
        "LOWESSFluidOutput": fluid_output,
    })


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
        grade_map.get(latest["PneumothoraxSize"], 2) <= 1
    )


# Summarize the last 8 hours of flow data into the metrics used for removal criteria.
def normalized_flow_limits(window_data):
    air_max = window_data["AirLeakFlow"].max()
    # BUG FIX: fluid is cumulative now, so the removal-relevant number is how
    # much was output DURING this window, not the running total-to-date.
    fluid_series = window_data["LOWESSFluidOutput"]
    fluid_rate = (fluid_series.max() - fluid_series.min()) / 8.0 if len(fluid_series) else 0.0
    pressure_mean = window_data["MeasuredPleuralPressure"].mean()
    pressure_min = window_data["MeasuredPleuralPressure"].min()
    pressure_ok = pressure_mean > 0.0 and pressure_min > 0.0
    meets_criteria = air_max <= 3000.0 and fluid_rate <= 40.0 and pressure_ok
    return air_max, fluid_rate, pressure_mean, pressure_ok, meets_criteria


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


# Estimate hourly chest tube removal decisions across all patients using flow and imaging rules.
def predict_removals_hourly(flow, cxr_data, manifest_data):
    records = []
    hourly = []
    flow = flow.copy()
    flow["Timestamp"] = pd.to_datetime(flow["Timestamp"])

    for _, patient in manifest_data.iterrows():
        studyid = patient["StudyID"]
        start_time = patient["SurgeryStart"]
        duration_hours = patient["DurationHours"]

        patient_flow = flow[flow["StudyID"] == studyid]
        patient_cxr = cxr_data[cxr_data["StudyID"] == studyid]
        profile = classify_patient_profile(patient_flow, start_time)
        force_no_removal = duration_hours >= 400

        removal_time = None
        removal_hour = None
        removal_probability_final = 0.0

        t_optimal = patient["TOptimal"]
        candidate_start = int(t_optimal) if pd.notna(t_optimal) else None
        if candidate_start is not None and candidate_start <= int(duration_hours) and not force_no_removal:
            candidate_range = range(candidate_start, int(duration_hours) + 1)
        else:
            candidate_range = []

        for hour in range(1, int(duration_hours) + 1):
            hour_end = start_time + pd.Timedelta(hours=hour)
            window_data = patient_flow[
                (patient_flow["Timestamp"] >= hour_end - pd.Timedelta(hours=8)) &
                (patient_flow["Timestamp"] <= hour_end)
            ]

            if window_data.empty:
                continue

            air_max, fluid_rate, pressure_mean, pressure_ok, meets_criteria = normalized_flow_limits(window_data)
            prob = 0.0 if force_no_removal else hourly_removal_probability(hour)

            cxr_valid = True
            if meets_criteria:
                cxr_valid = validate_cxr_for_removal(patient_cxr, hour_end)

            removal_candidate = hour in candidate_range and meets_criteria and cxr_valid and not force_no_removal
            if removal_candidate and removal_hour is None:
                removal_hour = hour
                removal_time = hour_end
                removal_probability_final = prob

            removal_decision = bool(hour == removal_hour and meets_criteria and cxr_valid and not force_no_removal)

            hourly.append({
                "StudyID": studyid,
                "Hour": hour,
                "Timestamp": hour_end,
                "AirLeakFlow_Max_8h": air_max,
                "FluidOutput_Rate_8h": fluid_rate,
                "PressureMean_8h": pressure_mean,
                "PressureOK_8h": pressure_ok,
                "MeetsFlowCriteria": meets_criteria,
                "CXRValid": cxr_valid,
                "RemovalProbability": prob,
                "RemovalDecision": removal_decision,
                "Profile": profile,
            })

        records.append({
            "StudyID": studyid,
            "SurgeryStart": start_time,
            "DurationHours": duration_hours,
            "Profile": profile,
            "RemovalTime": removal_time,
            "RemovalHour": removal_hour,
            "Removed": removal_time is not None,
            "RemovalProbability": removal_probability_final,
            "HoursUntilRemoval": removal_hour if removal_hour else None,
            "ForceNoRemoval": force_no_removal,
            "TOptimal": t_optimal,
})

    return pd.DataFrame(records), pd.DataFrame(hourly)


# Combine all generated per-patient flow tables into one study-wide data table.
def build_flow_table(manifest_data):
    return pd.concat([generate_flow(row) for _, row in manifest_data.iterrows()], ignore_index=True).sort_values(
        by=["StudyID", "Timestamp"]
    )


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


# Export the full set of study tables and summary files to a target directory.
def export_csv_outputs(num_patients=None, output_dir=None, seed=DEFAULT_SEED):
    if seed is not None:
        np.random.seed(seed)
    output_path = (
        Path(output_dir)
        if output_dir
        else Path(__file__).resolve().parent / "_scratch"
    )
    removal_path = output_path / "removal"
    removal_path.mkdir(parents=True, exist_ok=True)

    for filename in [
        "force_no_removal_report.csv",
        "hourly_feature_summary.csv",
        "hourly_removal_decisions.csv",
        "removal_predictions.csv",
    ]:
        legacy_path = output_path / filename
        if legacy_path.exists():
            legacy_path.unlink()

    manifest_data, cxr_data = generate_synthetic_data(num_patients)

    flow = build_flow_table(manifest_data)
    removal_predictions, hourly_removals = predict_removals_hourly(flow, cxr_data, manifest_data)

    flow_with_time = add_time_since_surgery(flow, manifest_data, "Timestamp")
    cxr_with_time = add_time_since_surgery(cxr_data, manifest_data, "EventDate")

    ct = removal_predictions[["StudyID", "TOptimal"]].copy()
    ct = round_numeric_columns(ct)
    ct.to_csv(output_path / "ct_removal_time.tab", sep="\t", index=False)

    summary_stats = build_hourly_feature_summary(flow_with_time, removal_predictions)
    summary_stats.to_csv(removal_path / "hourly_feature_summary.csv", index=False)

    force_no_removal_count = int(removal_predictions["ForceNoRemoval"].sum())
    pd.DataFrame({"ForceNoRemovalCount": [force_no_removal_count]}).to_csv(
        removal_path / "force_no_removal_report.csv",
        index=False,
    )

    flow_with_time["Timestamp"] = flow_with_time["Timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    cxr_with_time["EventDate"] = cxr_with_time["EventDate"].dt.strftime("%Y-%m-%d %H:%M")

    # HoursSinceSurgery was only needed to build the hourly summary above --
    # drop it before writing the professor-style patient tables so those
    # files keep the original column structure instead of leaking a helper
    # column.
    flow_output = flow_with_time.drop(columns=["HoursSinceSurgery"])
    cxr_output = cxr_with_time.drop(columns=["HoursSinceSurgery"])

    save_flow_table(round_numeric_columns(flow_output), output_path / "flow_pump_events.tab")
    removal_predictions = round_numeric_columns(removal_predictions)
    hourly_removals = round_numeric_columns(hourly_removals)
    removal_predictions.to_csv(removal_path / "removal_predictions.csv", index=False)
    hourly_removals.to_csv(removal_path / "hourly_removal_decisions.csv", index=False)
    cxr_output.to_csv(output_path / "cxr_events.tab", sep="\t", index=False)

    return {
        "manifest": manifest_data,
        "cxr": cxr_data,
        "flow": flow,
        "removal_predictions": removal_predictions,
        "hourly_removals": hourly_removals,
        "flow_with_time": flow_with_time,
        "cxr_with_time": cxr_with_time,
        "summary_stats": summary_stats,
    }


# Run the full export workflow for the synthetic chest tube dataset.
def main(num_patients=None, seed=DEFAULT_SEED, output_dir=None):
    export_csv_outputs(num_patients=num_patients, output_dir=output_dir, seed=seed)
    print(f"done (seed={seed})" if seed is not None else "done (unseeded)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic chest tube data.")
    parser.add_argument("--patients", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    main(num_patients=args.patients, seed=args.seed, output_dir=args.output_dir)