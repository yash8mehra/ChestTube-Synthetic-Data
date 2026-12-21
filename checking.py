import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from synthetic_generation.tableFlow import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_REAL_DIR,
    DEFAULT_SEED,
    TOPTIMAL_FLOOR_HOURS,
    WEIGHT_MEAN_KG,
    compute_toptimal,
    draw_weight,
    first_air_resolution_time,
    generate_cohort,
    load_reference,
)

SIGNALS = ["AirLeakFlow", "LOWESSFluidOutput", "MeasuredPleuralPressure"]
PATIENT_STATS = ["min", "median", "mean", "max"]
CXR_GRADES = ["Effusion", "PneumothoraxSize", "SubcuEmphysema"]


def load_tables(folder):
    folder = Path(folder)
    flow = pd.read_csv(
        folder / "flow_pump_events.tab",
        sep="\t",
        dtype={"StudyID": str},
        parse_dates=["Timestamp"],
    )
    cxr = pd.read_csv(
        folder / "cxr_events.tab",
        sep="\t",
        dtype={"StudyID": str},
        parse_dates=["EventDate"],
    )
    ct = pd.read_csv(folder / "ct_removal_time.tab", sep="\t", dtype={"StudyID": str})
    for column in SIGNALS:
        flow[column] = pd.to_numeric(flow[column], errors="raise")
    ct["TOptimal"] = pd.to_numeric(ct["TOptimal"], errors="raise")
    return flow, cxr, ct


def load_weights(folder):
    """Synthetic body weights in kg by patient. The real tables have none."""
    table = pd.read_csv(Path(folder) / "patient_weights.tab", sep="\t", dtype={"StudyID": str})
    return table.set_index("StudyID")["WeightKg"]


def per_patient_stats(flow, cxr, ct):
    flow = flow.sort_values(["StudyID", "Timestamp"])
    groups = flow.groupby("StudyID", sort=True)
    bounds = groups["Timestamp"].agg(["min", "max"])
    result = pd.DataFrame(index=bounds.index)
    result["DurationHours"] = (bounds["max"] - bounds["min"]).dt.total_seconds() / 3600
    result["Flow records"] = groups.size()
    for signal in SIGNALS:
        for statistic in PATIENT_STATS:
            result[f"{signal}.{statistic}"] = groups[signal].agg(statistic)
        result[f"{signal}.first"] = groups[signal].first()
    result["TOptimal"] = ct.set_index("StudyID")["TOptimal"].reindex(result.index)
    result["CXR events"] = cxr.groupby("StudyID").size().reindex(result.index, fill_value=0)

    extra_metrics = {}
    for signal in SIGNALS:
        step_std = {}
        autocorrelation = {}
        for study_id, patient in flow.groupby("StudyID", sort=True):
            values = patient[signal]
            step_std[study_id] = values.diff().std()
            autocorrelation[study_id] = (
                values.autocorr(lag=1)
                if len(values) > 1 and values.nunique() > 1
                else np.nan
            )
        extra_metrics[f"{signal}.step_std"] = pd.Series(step_std)
        extra_metrics[f"{signal}.lag1_autocorrelation"] = pd.Series(autocorrelation)
    for name, values in extra_metrics.items():
        result[name] = values.reindex(result.index)
    return result


def pooled_signal_comparison(real_flow, synthetic_flow):
    rows = []
    for signal in SIGNALS:
        real = real_flow[signal].dropna().to_numpy()
        synthetic = synthetic_flow[signal].dropna().to_numpy()
        rows.append({
            "signal": signal,
            "real_readings": len(real),
            "synthetic_readings": len(synthetic),
            "KS": ks_2samp(real, synthetic).statistic,
            "Wasserstein": wasserstein_distance(real, synthetic),
        })
    return pd.DataFrame(rows).set_index("signal")


def hourly_curves(flow, name):
    ordered = flow.sort_values(["StudyID", "Timestamp"]).copy()
    elapsed = ordered["Timestamp"] - ordered.groupby("StudyID")["Timestamp"].transform("min")
    ordered["Hour"] = np.floor(elapsed.dt.total_seconds() / 3600).astype(int)
    per_patient_hour = ordered.groupby(["StudyID", "Hour"])[SIGNALS].median().reset_index()
    curves = (
        per_patient_hour.groupby("Hour")[SIGNALS]
        .quantile([0.1, 0.5, 0.9])
        .rename_axis(index=["Hour", "Quantile"])
        .stack()
        .rename("Value")
        .reset_index()
    )
    curves["Dataset"] = name
    return curves[["Dataset", "Hour", "Quantile", "level_2", "Value"]].rename(
        columns={"level_2": "Signal"}
    )


def correlation_summary(flow):
    pooled = flow[SIGNALS].corr()
    per_patient = []
    for _, patient in flow.groupby("StudyID"):
        for left_index, left in enumerate(SIGNALS):
            for right in SIGNALS[left_index + 1:]:
                if patient[left].nunique() < 2 or patient[right].nunique() < 2:
                    value = np.nan
                else:
                    value = patient[left].corr(patient[right])
                per_patient.append({"pair": f"{left} / {right}", "correlation": value})
    per_patient = pd.DataFrame(per_patient)
    summary = per_patient.groupby("pair")["correlation"].agg(["mean", "std", "count"])
    return pooled, summary


def cxr_summary(flow, cxr):
    patient_ids = flow["StudyID"].drop_duplicates()
    events_per_patient = cxr.groupby("StudyID").size().reindex(patient_ids, fill_value=0)
    first_flow = flow.groupby("StudyID")["Timestamp"].min()
    last_flow = flow.groupby("StudyID")["Timestamp"].max()
    first_cxr = cxr.groupby("StudyID")["EventDate"].min()
    first_timing = (
        (first_cxr - first_flow.reindex(first_cxr.index))
        .dt.total_seconds()
        .div(3600)
        .dropna()
    )

    ordered = cxr.sort_values(["StudyID", "EventDate"])
    gap_hours = (
        ordered.groupby("StudyID")["EventDate"]
        .diff()
        .dt.total_seconds()
        .div(3600)
        .dropna()
    )
    persistence = {}
    for grade in CXR_GRADES:
        comparisons = ordered.groupby("StudyID")[grade].apply(
            lambda values: values.eq(values.shift()).iloc[1:]
        )
        persistence[grade] = comparisons.mean()
    grade_mix = {
        grade: cxr[grade].value_counts(normalize=True).sort_index().round(3).to_dict()
        for grade in CXR_GRADES
    }
    timing = cxr.merge(
        first_flow.rename("first_flow"),
        left_on="StudyID",
        right_index=True,
        how="left",
    ).merge(
        last_flow.rename("last_flow"),
        left_on="StudyID",
        right_index=True,
        how="left",
    )
    return {
        "events_per_patient": events_per_patient,
        "patients_with_cxr": int((events_per_patient > 0).sum()),
        "events_per_cxr_positive_patient": events_per_patient[events_per_patient > 0],
        "first_film_hours_from_first_flow": first_timing,
        "gap_hours": gap_hours,
        "persistence": persistence,
        "grade_mix": grade_mix,
        "films_before_flow_start_share": float(
            (timing["EventDate"] < timing["first_flow"]).mean()
        ),
        "films_after_flow_end_share": float(
            (timing["EventDate"] > timing["last_flow"]).mean()
        ),
        "effusion_above_O_count": int(
            timing["Effusion"].isin(["T", "TH"]).sum()
        ),
    }


def standardized_profile_features(real, synthetic):
    features = [
        f"{signal}.{statistic}"
        for signal in SIGNALS
        for statistic in ["median", "mean"]
    ] + ["DurationHours", "Flow records", "TOptimal"]
    reference = real[features].astype(float).dropna()
    generated = synthetic[features].astype(float).dropna()
    if reference.empty or generated.empty:
        raise ValueError("Nearest-neighbor comparison requires complete patient profiles")
    center = reference.mean()
    scale = reference.std().replace(0, 1).fillna(1)
    return (reference - center) / scale, (generated - center) / scale


def closest_patient_profiles(real, synthetic):
    reference, generated = standardized_profile_features(real, synthetic)
    rows = []
    for study_id, patient in generated.iterrows():
        distances = np.sqrt(((reference - patient) ** 2).mean(axis=1))
        nearest_id = distances.idxmin()
        rows.append({
            "synthetic_id": study_id,
            "nearest_real_id": nearest_id,
            "standardized_rms_distance": distances.loc[nearest_id],
        })
    return pd.DataFrame(rows).set_index("synthetic_id")


def real_leave_one_out_nearest_distances(real):
    reference, _ = standardized_profile_features(real, real)
    if len(reference) < 2:
        raise ValueError("Leave-one-out distances require at least two complete real profiles")
    distances = {}
    for study_id, patient in reference.iterrows():
        candidates = np.sqrt(((reference - patient) ** 2).mean(axis=1)).drop(index=study_id)
        distances[study_id] = candidates.min()
    return pd.Series(distances, name="standardized_rms_distance")


def exact_flow_matches(real_flow, synthetic_flow):
    real_signatures = {}
    for study_id, patient in real_flow.sort_values(["StudyID", "Timestamp"]).groupby("StudyID"):
        values = patient[SIGNALS].to_numpy(dtype=float)
        real_signatures[(values.shape, values.tobytes())] = study_id
    matches = []
    for study_id, patient in synthetic_flow.sort_values(["StudyID", "Timestamp"]).groupby("StudyID"):
        values = patient[SIGNALS].to_numpy(dtype=float)
        signature = (values.shape, values.tobytes())
        if signature in real_signatures:
            matches.append((study_id, real_signatures[signature]))
    return matches


def toptimal_summary(flow, cxr, weights=None, use_fluid=True, use_cxr=True):
    average_weight = np.mean(list(WEIGHT_MEAN_KG.values()))
    values = {}
    for study_id, group in flow.sort_values(["StudyID", "Timestamp"]).groupby("StudyID"):
        patient_cxr = cxr[cxr["StudyID"] == study_id]
        value = compute_toptimal(
            group,
            patient_cxr,
            kg=average_weight if weights is None else weights[study_id],
            use_fluid=use_fluid,
            use_cxr=use_cxr,
        )
        values[study_id] = value
    return pd.Series(values, dtype=float, name="ReconstructedTOptimal")


def rule_agreement(recomputed, ct):
    """How many patients who meet the rule inside the recording have that same stored label."""
    stored = ct.set_index("StudyID")["TOptimal"].reindex(recomputed.index)
    common = recomputed.notna() & stored.notna()
    # The rule cannot return less than 24 h, so labels below it compare as 24 h.
    agree = np.isclose(
        recomputed[common],
        stored[common].clip(lower=TOPTIMAL_FLOOR_HOURS),
        atol=0.0005,
        rtol=0.0,
    )
    return int(recomputed.notna().sum()), int(agree.sum())


def real_agreement_by_weight(flow, cxr, ct, seed, repetitions=20):
    """Real weights are unknown, so repeat the label check with plausible random ones."""
    rng = np.random.default_rng(seed)
    patients = flow["StudyID"].unique()
    counts = []
    for _ in range(repetitions):
        weights = {study_id: draw_weight(rng)[1] for study_id in patients}
        counts.append(rule_agreement(toptimal_summary(flow, cxr, weights), ct))
    return pd.DataFrame(counts, columns=["met", "agreement"])


def first_criterion_summary(flow):
    ordered = flow.sort_values(["StudyID", "Timestamp"])
    resolution = pd.Series({
        study_id: first_air_resolution_time(patient)
        for study_id, patient in ordered.groupby("StudyID", sort=True)
    })
    bounds = ordered.groupby("StudyID")["Timestamp"].agg(["min", "max"])
    duration = (bounds["max"] - bounds["min"]).dt.total_seconds() / 3600.0
    labels = ["<12h", "12-24h", "24-48h", "48-100h", ">100h"]
    groups = pd.cut(resolution, [0, 12, 24, 48, 100, np.inf], labels=labels)
    denominator = len(resolution)
    shares = (groups.value_counts().reindex(labels, fill_value=0) / denominator).round(3)
    shares.loc["never met"] = resolution.isna().mean().round(3)
    median_stay = duration.groupby(groups, observed=False).median().reindex(labels).round(1)
    return pd.DataFrame({
        "share": shares,
        "median_stay_hours": median_stay.reindex(shares.index),
    })


def flat_run_readings(steps, minimum=6):
    """Count readings inside runs of at least `minimum` unchanged steps (1 hour)."""
    padded = np.r_[False, np.asarray(steps) == 0, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    lengths = edges[1::2] - edges[::2]
    return int(lengths[lengths >= minimum].sum())


def lag1(values):
    values = pd.Series(np.asarray(values, dtype=float))
    return values.autocorr(lag=1) if len(values) > 2 and values.nunique() > 1 else np.nan


def panel_patient_rows(flow):
    """Per-patient inputs for the scale and shape panel."""
    rows = {}
    for study_id, patient in flow.sort_values(["StudyID", "Timestamp"]).groupby("StudyID"):
        air = patient["AirLeakFlow"].to_numpy(dtype=float)
        fluid = patient["LOWESSFluidOutput"].to_numpy(dtype=float)
        pressure = patient["MeasuredPleuralPressure"].to_numpy(dtype=float)
        steps = np.diff(fluid)
        hours = (
            patient["Timestamp"].iloc[-1] - patient["Timestamp"].iloc[0]
        ).total_seconds() / 3600.0
        rows[study_id] = {
            "Fluid per-patient mean": fluid.mean(),
            "Fluid per-patient max": fluid.max(),
            "Fluid step SD": steps.std(ddof=1),
            "Fluid negative steps, share": (steps < 0).mean(),
            "Fluid zero steps, share": (steps == 0).mean(),
            "Fluid readings in flat runs of 1 h or more, share": flat_run_readings(steps) / len(fluid),
            "Fluid increment lag-1 autocorrelation": lag1(steps),
            "Patients starting fluid at 0, share": float(fluid[0] == 0),
            "Air first reading": air[0],
            "Air per-patient max": air.max(),
            "Air step SD": np.diff(air).std(ddof=1),
            "Air lag-1 autocorrelation": lag1(air),
            "Patients with max air leak below 5, share": float(air.max() < 5),
            "Quiet-patient air readings above 50, share": (
                (air > 50).mean() if np.median(air) < 5 else np.nan
            ),
            "Pressure per-patient min": pressure.min(),
            "Pressure per-patient mean": pressure.mean(),
            "Pressure per-patient max": pressure.max(),
            "Pressure step SD": np.diff(pressure).std(ddof=1),
            "Pressure lag-1 autocorrelation": lag1(pressure),
            "Missing readings, share": 1 - len(patient) / (round(hours * 6) + 1),
            "_peak": np.argmax(air) / (len(air) - 1) if air.max() > 0 else np.nan,
            "_high_pressure": (pressure > 4).sum(),
            "_readings": len(patient),
        }
    return pd.DataFrame(rows).T


def panel_values(rows):
    values = rows[[column for column in rows if not column.startswith("_")]].mean()
    values["Air per-patient max, median"] = rows["Air per-patient max"].median()
    values["Air peak location, median fraction of trace"] = rows["_peak"].median()
    values["Pressure readings above 4, share"] = rows["_high_pressure"].sum() / rows["_readings"].sum()
    return values


def scale_panel(real_flow, synthetic_flow, repetitions, seed):
    """Compare cohort-level values with a patient bootstrap of the real cohort."""
    real = panel_patient_rows(real_flow)
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame([
        panel_values(real.iloc[rng.integers(0, len(real), len(real))])
        for _ in range(repetitions)
    ])
    panel = pd.DataFrame({
        "real": panel_values(real),
        "real_95_low": draws.quantile(0.025),
        "real_95_high": draws.quantile(0.975),
        "synthetic": panel_values(panel_patient_rows(synthetic_flow)),
    })
    panel["inside"] = panel["synthetic"].between(panel["real_95_low"], panel["real_95_high"])
    panel.index.name = "metric"
    return panel


def extremes(flow):
    return flow[SIGNALS].agg(["min", "max"]).T


def longest_run(mask):
    padded = np.r_[False, np.asarray(mask), False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return int((edges[1::2] - edges[::2]).max()) if edges.size else 0


def lag_correlation(values, lag):
    """Autocorrelation at a given number of readings; empty for constant or short series."""
    if len(values) <= lag + 2:
        return np.nan
    left, right = values[:-lag], values[lag:]
    if np.std(left) == 0 or np.std(right) == 0:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def pair_correlation(left, right):
    if np.std(left) == 0 or np.std(right) == 0:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def patient_statistics(flow, cxr, ct):
    """Every per-patient statistic that is compared, one row per patient."""
    labels = ct.set_index("StudyID")["TOptimal"]
    films = {study_id: group for study_id, group in cxr.groupby("StudyID")}
    rows = {}
    for study_id, patient in flow.sort_values(["StudyID", "Timestamp"]).groupby("StudyID"):
        air = patient["AirLeakFlow"].to_numpy(dtype=float)
        fluid = patient["LOWESSFluidOutput"].to_numpy(dtype=float)
        pressure = patient["MeasuredPleuralPressure"].to_numpy(dtype=float)
        start, end = patient["Timestamp"].iloc[0], patient["Timestamp"].iloc[-1]
        hours = (patient["Timestamp"] - start).dt.total_seconds().to_numpy() / 3600.0
        duration = hours[-1]
        resolution = first_air_resolution_time(patient)
        third = duration / 3
        row = {
            ("Stay", "Recording length, h"): duration,
            ("Stay", "Readings"): len(patient),
            ("Stay", "Missing readings, share"): 1 - len(patient) / (round(duration * 6) + 1),
            ("Stay", "TOptimal, h"): labels.get(study_id, np.nan),
            ("Stay", "First time air leak is settled, h"): resolution,
            ("Stay", "Air leak never settles, share"): float(np.isnan(resolution)),
        }

        steps = np.diff(air)
        settled = hours > resolution if np.isfinite(resolution) else np.zeros(len(air), dtype=bool)
        row.update({
            ("Air leak", "First reading"): air[0],
            ("Air leak", "Minimum"): air.min(),
            ("Air leak", "10th percentile"): np.quantile(air, 0.1),
            ("Air leak", "25th percentile"): np.quantile(air, 0.25),
            ("Air leak", "Median"): np.median(air),
            ("Air leak", "75th percentile"): np.quantile(air, 0.75),
            ("Air leak", "90th percentile"): np.quantile(air, 0.9),
            ("Air leak", "Mean"): air.mean(),
            ("Air leak", "Maximum"): air.max(),
            ("Air leak", "Standard deviation"): air.std(ddof=1),
            ("Air leak", "Zero readings, share"): (air == 0).mean(),
            ("Air leak", "Longest run of zeros, h"): longest_run(air == 0) / 6,
            ("Air leak", "Readings above 30, share"): (air > 30).mean(),
            ("Air leak", "Readings above 100, share"): (air > 100).mean(),
            ("Air leak", "Crossings of 30 per 24 h"): (
                np.count_nonzero(np.diff(air > 30)) / duration * 24
            ),
            ("Air leak", "Median in first third"): np.median(air[hours <= third]),
            ("Air leak", "Median in last third"): np.median(air[hours >= 2 * third]),
            ("Air leak", "Mean after settling"): air[settled].mean() if settled.any() else np.nan,
            ("Air leak", "Readings above 30 after settling, share"): (
                (air[settled] > 30).mean() if settled.any() else np.nan
            ),
            ("Air leak", "Position of the peak, fraction of recording"): (
                np.argmax(air) / (len(air) - 1) if air.max() > 0 else np.nan
            ),
            ("Air leak", "Step standard deviation"): steps.std(ddof=1),
            ("Air leak", "Typical step, mean absolute"): np.abs(steps).mean(),
            ("Air leak", "Autocorrelation, 10 min"): lag_correlation(air, 1),
            ("Air leak", "Autocorrelation, 1 h"): lag_correlation(air, 6),
            ("Air leak", "Autocorrelation, 6 h"): lag_correlation(air, 36),
        })
        if np.isfinite(resolution) and resolution > 8.3:
            high = np.flatnonzero((air > 30) & (hours <= resolution - 7.8))
            last = high[-1]
            since = hours - hours[last]
            low = np.flatnonzero((air < 5) & (since > 0))
            row.update({
                ("Air-leak drop", "Median in the 3 h before"): np.median(
                    air[(since > -3) & (since <= 0)]
                ),
                ("Air-leak drop", "Median in the 1st hour after"): np.median(
                    air[(since > 0) & (since <= 1.05)]
                ),
                ("Air-leak drop", "Median 1 to 3 h after"): np.median(
                    air[(since > 1) & (since <= 3)]
                ),
                ("Air-leak drop", "Median 3 to 8 h after"): np.median(
                    air[(since > 3) & (since <= 8)]
                ),
                ("Air-leak drop", "Hours until below 5"): since[low[0]] if low.size else np.nan,
                ("Air-leak drop", "Readings above 30 before it, share"): (air[: last + 1] > 30).mean(),
            })

        steps = np.diff(fluid)
        first_day = hours <= 24
        row.update({
            ("Fluid", "First reading"): fluid[0],
            ("Fluid", "Starts at 0, share"): float(fluid[0] == 0),
            ("Fluid", "Median"): np.median(fluid),
            ("Fluid", "Mean"): fluid.mean(),
            ("Fluid", "Maximum"): fluid.max(),
            ("Fluid", "Output per 24 h"): (fluid[-1] - fluid[0]) / duration * 24,
            ("Fluid", "Output in first 24 h"): fluid[first_day][-1] - fluid[0],
            ("Fluid", "Share of output in first half"): (
                (np.interp(duration / 2, hours, fluid) - fluid[0]) / (fluid[-1] - fluid[0])
                if fluid[-1] > fluid[0] else np.nan
            ),
            ("Fluid", "Unchanged steps, share"): (steps == 0).mean(),
            ("Fluid", "Falling steps, share"): (steps < 0).mean(),
            ("Fluid", "Steps above 10, share"): (steps > 10).mean(),
            ("Fluid", "Readings in flat runs of 1 h or more, share"): (
                flat_run_readings(steps) / len(fluid)
            ),
            ("Fluid", "Longest flat run, h"): longest_run(steps == 0) / 6,
            ("Fluid", "Largest single rise"): steps.max(),
            ("Fluid", "Largest single fall"): -min(steps.min(), 0.0),
            ("Fluid", "Step standard deviation"): steps.std(ddof=1),
            ("Fluid", "Step autocorrelation, 10 min"): lag_correlation(steps, 1),
            ("Fluid", "Step autocorrelation, 1 h"): lag_correlation(steps, 6),
        })

        steps = np.diff(pressure)
        row.update({
            ("Pressure", "First reading"): pressure[0],
            ("Pressure", "Minimum"): pressure.min(),
            ("Pressure", "10th percentile"): np.quantile(pressure, 0.1),
            ("Pressure", "Median"): np.median(pressure),
            ("Pressure", "Mean"): pressure.mean(),
            ("Pressure", "90th percentile"): np.quantile(pressure, 0.9),
            ("Pressure", "Maximum"): pressure.max(),
            ("Pressure", "Standard deviation"): pressure.std(ddof=1),
            ("Pressure", "Skewness"): pd.Series(pressure).skew(),
            ("Pressure", "Readings above 4, share"): (pressure > 4).mean(),
            ("Pressure", "Unchanged steps, share"): (steps == 0).mean(),
            ("Pressure", "Step standard deviation"): steps.std(ddof=1),
            ("Pressure", "Autocorrelation, 10 min"): lag_correlation(pressure, 1),
            ("Pressure", "Autocorrelation, 1 h"): lag_correlation(pressure, 6),
            ("Pressure", "Autocorrelation, 6 h"): lag_correlation(pressure, 36),
            ("Links between signals", "Air leak and fluid"): pair_correlation(air, fluid),
            ("Links between signals", "Air leak and pressure"): pair_correlation(air, pressure),
            ("Links between signals", "Fluid and pressure"): pair_correlation(fluid, pressure),
        })

        # X-ray rows use only patients who have films (15 of the 79 real patients).
        if study_id in films:
            own = films[study_id].sort_values("EventDate")
            times = own["EventDate"]
            gaps = times.diff().dt.total_seconds().dropna() / 3600.0
            severe = own[CXR_GRADES].isin(["T", "TH"])
            row.update({
                ("X-ray", "Films per day of recording"): len(own) / duration * 24,
                ("X-ray", "First film, h from first reading"): (
                    (times.iloc[0] - start).total_seconds() / 3600.0
                ),
                ("X-ray", "Hours between films"): gaps.mean() if len(gaps) else np.nan,
                ("X-ray", "Films before 08:00, share"): (times.dt.hour < 8).mean(),
                ("X-ray", "Films after the recording, share"): (times > end).mean(),
                ("X-ray", "Any T or TH finding, share"): float(severe.to_numpy().any()),
                **{
                    ("X-ray", f"{grade} above Z, share of films"): (own[grade] != "Z").mean()
                    for grade in CXR_GRADES
                },
                **{
                    ("X-ray", f"{grade} unchanged between films, share"): (
                        own[grade].eq(own[grade].shift()).iloc[1:].mean() if len(own) > 1 else np.nan
                    )
                    for grade in CXR_GRADES
                },
            })
        rows[study_id] = row
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.columns = pd.MultiIndex.from_tuples(result.columns, names=["group", "statistic"])
    return result


def ks_distances(values, size, orders):
    """KS distance between the first `size` items of each ordering and the rest."""
    ranked = np.argsort(values, kind="stable")
    ordered = values[ranked]
    block_end = np.r_[ordered[1:] != ordered[:-1], True]
    in_first = np.zeros(orders.shape, dtype=float)
    np.put_along_axis(in_first, orders[:, :size], 1.0, axis=1)
    in_first = in_first[:, ranked]
    gap = np.cumsum(in_first, axis=1) / size - np.cumsum(1 - in_first, axis=1) / (len(values) - size)
    return np.abs(gap[:, block_end]).max(axis=1)


def compare_statistics(real, synthetic, repetitions, seed):
    """Compare each statistic's average and its spread across patients.

    close: the average is inside the real 95% bootstrap range and the distribution
    is not detectably different (permutation p >= 0.05). fair: one of the two. off: neither.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for column in real.columns:
        reference = real[column].dropna().to_numpy(dtype=float)
        generated = synthetic[column].dropna().to_numpy(dtype=float)
        draws = rng.choice(reference, size=(repetitions, reference.size)).mean(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975])
        pooled = np.concatenate([reference, generated])
        orders = np.vstack([
            np.arange(pooled.size),
            rng.permuted(np.tile(np.arange(pooled.size), (999, 1)), axis=1),
        ])
        distances = ks_distances(pooled, reference.size, orders)
        pvalue = float((distances >= distances[0] - 1e-12).mean())
        inside = low <= generated.mean() <= high
        rows.append({
            "group": column[0],
            "statistic": column[1],
            "real_mean": reference.mean(),
            "real_95_low": low,
            "real_95_high": high,
            "synthetic_mean": generated.mean(),
            "real_median": np.median(reference),
            "synthetic_median": np.median(generated),
            "real_sd": reference.std(ddof=1),
            "synthetic_sd": generated.std(ddof=1),
            "KS": distances[0],
            "KS_pvalue": pvalue,
            "verdict": ["off", "fair", "close"][int(inside) + int(pvalue >= 0.05)],
        })
    return pd.DataFrame(rows).set_index(["group", "statistic"])


def held_out_test(real_dir, seed, folds=4, rounds=3):
    """Build the generator from part of the real patients and compare it with the rest.

    Each held-out group is compared with synthetic patients made from the other real
    patients, and with those other real patients themselves. The second comparison is
    the score a perfect generator would get. X-rays are left out: only 15 real patients
    have them. The generator's fixed settings were still chosen using all real patients.
    """
    flow, cxr, ct = load_tables(real_dir)
    reference = load_reference(real_dir)
    real = patient_statistics(flow, cxr, ct).drop(columns="X-ray", level="group")
    real.index = real.index.astype(str)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(rounds):
        for held_out in np.array_split(rng.permutation(reference["StudyID"].to_numpy()), folds):
            training = reference[~reference["StudyID"].isin(held_out)].reset_index(drop=True)
            new_flow, new_cxr, manifest = generate_cohort(len(training), training, rng)
            synthetic = patient_statistics(
                new_flow, new_cxr, manifest[["StudyID", "TOptimal"]]
            )
            for name, other in [
                ("Synthetic patients", synthetic), ("Other real patients", real.loc[training["StudyID"]])
            ]:
                result = compare_statistics(real.loc[held_out], other[real.columns], 500, seed)
                shares = result["verdict"].value_counts(normalize=True)
                rows.append({
                    "Held-out patients compared with": name,
                    **{verdict: shares.get(verdict, 0.0) for verdict in ["close", "fair", "off"]},
                    "KS distance": result["KS"].mean(),
                })
    return pd.DataFrame(rows).groupby("Held-out patients compared with", sort=False).mean()


def format_stats(series):
    return series.describe().round(2).to_dict()


def real_half_split_noise_floor(real_flow, repetitions=200, seed=DEFAULT_SEED):
    rng = np.random.default_rng(seed)
    patients = list(real_flow["StudyID"].drop_duplicates())
    rows = []
    for repetition in range(repetitions):
        shuffled = rng.permutation(patients)
        midpoint = len(shuffled) // 2
        left_ids = set(shuffled[:midpoint])
        right_ids = set(shuffled[midpoint:])
        left = real_flow[real_flow["StudyID"].isin(left_ids)]
        right = real_flow[real_flow["StudyID"].isin(right_ids)]
        for signal in SIGNALS:
            statistic = ks_2samp(
                left[signal].dropna().to_numpy(),
                right[signal].dropna().to_numpy(),
            ).statistic
            rows.append({"signal": signal, "KS": statistic})
    frame = pd.DataFrame(rows)
    return frame.groupby("signal")["KS"].agg(
        ["median", "min", "max"]
    ).round(3)


def first_16h_features(flow, ct):
    groups = flow.sort_values(["StudyID", "Timestamp"]).groupby("StudyID")
    rows = []
    t_optimal = ct.set_index("StudyID")["TOptimal"]
    for study_id, patient in groups:
        start = patient["Timestamp"].iloc[0]
        window = patient[
            patient["Timestamp"] <= start + pd.Timedelta(hours=16)
        ]
        if window.empty:
            continue
        row = {"StudyID": study_id}
        for signal in SIGNALS:
            values = window[signal].dropna()
            row[f"{signal}.first16_mean"] = values.mean()
            row[f"{signal}.first16_median"] = values.median()
            row[f"{signal}.first16_std"] = values.std()
        row["TOptimal"] = t_optimal.reindex([study_id]).iloc[0]
        rows.append(row)
    return pd.DataFrame(rows).set_index("StudyID")


def label_signal_tests(real_flow, real_ct, synthetic_flow, synthetic_ct, seed=DEFAULT_SEED):
    real_features = first_16h_features(real_flow, real_ct)
    synthetic_features = first_16h_features(synthetic_flow, synthetic_ct)
    rows = []
    for name, features in [("Real", real_features), ("Synthetic", synthetic_features)]:
        complete = features.dropna(subset=["TOptimal", "AirLeakFlow.first16_mean"])
        correlation = spearmanr(
            complete["AirLeakFlow.first16_mean"],
            complete["TOptimal"],
        )
        rows.append({
            "dataset": name,
            "spearman_air_mean_16h_vs_TOptimal": correlation.statistic,
            "pvalue": correlation.pvalue,
            "n": len(complete),
        })

    feature_columns = [
        column for column in synthetic_features.columns
        if column != "TOptimal"
    ]
    train = synthetic_features.dropna(subset=["TOptimal"] + feature_columns)
    test = real_features.dropna(subset=["TOptimal"] + feature_columns)
    train_y = (train["TOptimal"] > 24).astype(int)
    test_y = (test["TOptimal"] > 24).astype(int)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=seed),
    )
    model.fit(train[feature_columns], train_y)
    transfer = model.predict_proba(test[feature_columns])[:, 1]
    real_only = cross_val_predict(
        model,
        test[feature_columns],
        test_y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        method="predict_proba",
    )[:, 1]
    aucs = pd.DataFrame(
        [
            ("Train synthetic, test real", *bootstrap_auc(test_y, transfer, seed)),
            ("Real only, 5-fold", *bootstrap_auc(test_y, real_only, seed)),
        ],
        columns=["test", "AUC", "95_low", "95_high"],
    ).set_index("test")
    return pd.DataFrame(rows).set_index("dataset"), aucs


def bootstrap_auc(labels, scores, seed, repetitions=2000):
    """AUC with a percentile interval; patients are resampled and repeats are kept."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < repetitions:
        chosen = rng.integers(0, len(labels), len(labels))
        if np.unique(labels[chosen]).size == 2:
            draws.append(roc_auc_score(labels[chosen], scores[chosen]))
    low, high = np.quantile(draws, [0.025, 0.975])
    return roc_auc_score(labels, scores), low, high


def real_vs_synthetic_classifier(real_flow, synthetic_flow, real_cxr, synthetic_cxr,
                                  real_ct, synthetic_ct,
                                  seed=DEFAULT_SEED, use_cxr=True):
    real_features = per_patient_stats(
        real_flow,
        real_cxr,
        real_ct,
    )
    synthetic_features = per_patient_stats(
        synthetic_flow,
        synthetic_cxr,
        synthetic_ct,
    )
    real_features["dataset"] = 0
    synthetic_features["dataset"] = 1
    combined = pd.concat([real_features, synthetic_features])
    classifier_columns = [
        column for column in combined.columns
        if column != "TOptimal"
        and column != "dataset"
        and (use_cxr or column != "CXR events")
        and pd.api.types.is_numeric_dtype(combined[column])
    ]
    complete = combined.dropna(subset=classifier_columns + ["dataset"])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
    )
    predictions = cross_val_predict(
        model,
        complete[classifier_columns],
        complete["dataset"],
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        method="predict_proba",
    )[:, 1]
    patient_auc = roc_auc_score(complete["dataset"], predictions)
    model.fit(complete[classifier_columns], complete["dataset"])
    logistic = model.named_steps["logisticregression"]
    drivers = pd.Series(
        np.abs(logistic.coef_[0]),
        index=classifier_columns,
    ).sort_values(ascending=False).head(10)
    return float(patient_auc), drivers


def six_hour_window_classifier(real_flow, synthetic_flow, seed=DEFAULT_SEED):
    frames = []
    for dataset, flow in [("real", real_flow), ("synthetic", synthetic_flow)]:
        ordered = flow.sort_values(["StudyID", "Timestamp"]).copy()
        elapsed = (
            ordered["Timestamp"] - ordered.groupby("StudyID")["Timestamp"].transform("min")
        ).dt.total_seconds() / 3600.0
        ordered["Window"] = np.floor(elapsed / 6).astype(int)
        grouped = ordered.groupby(["StudyID", "Window"])[SIGNALS].median().reset_index()
        grouped["dataset"] = 0 if dataset == "real" else 1
        frames.append(grouped)
    combined = pd.concat(frames, ignore_index=True)
    feature_columns = SIGNALS
    complete = combined.dropna(subset=feature_columns + ["dataset", "StudyID"])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
    )
    patient_groups = complete["StudyID"].astype(str)
    predictions = cross_val_predict(
        model,
        complete[feature_columns],
        complete["dataset"],
        groups=patient_groups,
        cv=GroupKFold(n_splits=5),
        method="predict_proba",
    )[:, 1]
    auc = roc_auc_score(complete["dataset"], predictions)
    model.fit(complete[feature_columns], complete["dataset"])
    logistic = model.named_steps["logisticregression"]
    drivers = pd.Series(
        np.abs(logistic.coef_[0]),
        index=feature_columns,
    ).sort_values(ascending=False)
    return float(auc), drivers


def create_report(real_dir, synthetic_dir, output_dir, bootstrap_reps=500, seed=DEFAULT_SEED):
    real_flow, real_cxr, real_ct = load_tables(real_dir)
    synthetic_flow, synthetic_cxr, synthetic_ct = load_tables(synthetic_dir)
    real = per_patient_stats(real_flow, real_cxr, real_ct)
    synthetic = per_patient_stats(synthetic_flow, synthetic_cxr, synthetic_ct)
    statistics = compare_statistics(
        patient_statistics(real_flow, real_cxr, real_ct),
        patient_statistics(synthetic_flow, synthetic_cxr, synthetic_ct),
        bootstrap_reps,
        seed,
    )
    verdicts = (
        statistics.groupby(level="group", sort=False)["verdict"].value_counts().unstack(fill_value=0)
        .reindex(columns=["close", "fair", "off"], fill_value=0)
    )
    real_recomputed = toptimal_summary(real_flow, real_cxr)
    synthetic_weights = load_weights(synthetic_dir)
    synthetic_recomputed = toptimal_summary(synthetic_flow, synthetic_cxr, synthetic_weights)
    never_met = pd.DataFrame({
        name: {
            "full rule": recomputed.isna().mean(),
            "without fluid": toptimal_summary(flow, cxr, weights, use_fluid=False).isna().mean(),
            "without CXR": toptimal_summary(flow, cxr, weights, use_cxr=False).isna().mean(),
            "air only": toptimal_summary(flow, cxr, weights, use_fluid=False, use_cxr=False).isna().mean(),
        }
        for name, flow, cxr, weights, recomputed in [
            ("real", real_flow, real_cxr, None, real_recomputed),
            ("synthetic", synthetic_flow, synthetic_cxr, synthetic_weights, synthetic_recomputed),
        ]
    })
    synthetic_agreement = rule_agreement(synthetic_recomputed, synthetic_ct)
    real_agreement = real_agreement_by_weight(real_flow, real_cxr, real_ct, seed)
    agreement_text = (
        f"real {real_agreement['agreement'].mean():.0f} of {real_agreement['met'].mean():.0f} "
        f"(average over {len(real_agreement)} sets of random weights; agreement ranges from "
        f"{real_agreement['agreement'].min()} to {real_agreement['agreement'].max()}), "
        f"synthetic {synthetic_agreement[1]} of {synthetic_agreement[0]}"
    )
    held_out = held_out_test(real_dir, seed)
    signal_auc, _ = real_vs_synthetic_classifier(
        real_flow, synthetic_flow, real_cxr, synthetic_cxr,
        real_ct, synthetic_ct, seed=seed, use_cxr=False,
    )
    noise_floor = real_half_split_noise_floor(real_flow, repetitions=200, seed=seed)
    label_spearman, label_aucs = label_signal_tests(
        real_flow, real_ct, synthetic_flow, synthetic_ct, seed=seed
    )
    classifier_auc, classifier_drivers = real_vs_synthetic_classifier(
        real_flow, synthetic_flow, real_cxr, synthetic_cxr,
        real_ct, synthetic_ct, seed=seed,
    )
    window_auc, window_drivers = six_hour_window_classifier(
        real_flow, synthetic_flow, seed=seed
    )
    pooled = pooled_signal_comparison(real_flow, synthetic_flow)
    curves = pd.concat(
        [hourly_curves(real_flow, "real"), hourly_curves(synthetic_flow, "synthetic")],
        ignore_index=True,
    )
    real_cxr_stats = cxr_summary(real_flow, real_cxr)
    synthetic_cxr_stats = cxr_summary(synthetic_flow, synthetic_cxr)
    real_correlations, real_patient_correlations = correlation_summary(real_flow)
    synthetic_correlations, synthetic_patient_correlations = correlation_summary(synthetic_flow)
    real_resolution = first_criterion_summary(real_flow)
    synthetic_resolution = first_criterion_summary(synthetic_flow)
    panel = scale_panel(real_flow, synthetic_flow, bootstrap_reps, seed)
    toptimal_rows = pd.DataFrame({
        name: {
            "stored values present": f"{values.notna().sum()} of {len(values)}",
            "exactly 24 h, share": f"{(values == 24).mean():.3f}",
            "24 h or less, share": f"{(values <= 24).mean():.3f}",
            "quantiles 10/25/50/75/90%": " / ".join(
                f"{value:.1f}" for value in values.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
            ),
        }
        for name, values in [("real", real_ct["TOptimal"]), ("synthetic", synthetic_ct["TOptimal"])]
    })
    closest = closest_patient_profiles(real, synthetic)
    real_nearest = real_leave_one_out_nearest_distances(real)
    synthetic_nearest = closest["standardized_rms_distance"]
    nearest_summary = pd.DataFrame({
        "real_leave_one_out": real_nearest.describe(
            percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        ),
        "synthetic_to_real": synthetic_nearest.describe(
            percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        ),
    })
    paired_target_count = len(set(real_flow["StudyID"]) & set(real_ct["StudyID"]))
    exact_matches = exact_flow_matches(real_flow, synthetic_flow)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curve_path = output_dir / "comparison_hourly_curves.csv"
    curves.to_csv(curve_path, index=False)
    report_path = output_dir / "comparison_report.txt"

    lines = [
        "RAW-TABLE COMPARISON",
        "====================",
        f"Real patients: {len(real)}; synthetic patients: {len(synthetic)}",
        f"Bootstrap resamples: {bootstrap_reps}; seed: {seed}",
        "",
        "HOW TO READ THIS",
        (
            f"Synthetic patients borrow duration, TOptimal and air-resolution time from {paired_target_count} "
            "real patients, with jitter. Those rows match by construction, and every quantity below was tuned "
            "on the same real patients. This is a similarity check, not independent validation."
        ),
        "",
        "SCALE AND SHAPE PANEL",
        "Real ranges are 95% patient-bootstrap intervals.",
        panel.round(3).to_string(),
        f"Inside the real range: {int(panel['inside'].sum())} of {len(panel)}",
        "",
        "EXTREMES",
        "Real:\n" + extremes(real_flow).to_string(),
        "Synthetic:\n" + extremes(synthetic_flow).to_string(),
        "",
        "FIRST AIR-CRITERION TIME BY WHOLE COHORT",
        "Shares include patients who never met the criterion; stay medians use the same time bins.",
        "Real:\n" + real_resolution.to_string(),
        "Synthetic:\n" + synthetic_resolution.to_string(),
        "",
        "TOPTIMAL",
        toptimal_rows.to_string(),
        "Share of patients who never meet the criteria inside the recording:",
        never_met.round(3).to_string(),
        "Rule recomputed from the signals vs stored TOptimal, for patients who meet it inside the recording:",
        agreement_text,
        f"Synthetic weights (kg): {format_stats(synthetic_weights)}",
        "",
        "HELD-OUT TEST",
        "The generator is rebuilt from three quarters of the real patients and compared with the rest,",
        "12 times. The second row compares real patients with real patients, the best score possible.",
        "X-rays are left out, and the generator's fixed settings were chosen using all real patients.",
        held_out.round(3).to_string(),
        "",
        "EVERY PER-PATIENT STATISTIC",
        "close: the average is inside the real 95% range and the spread across patients is not",
        "detectably different (KS permutation p >= 0.05). fair: one of the two. off: neither.",
        "With this many rows, a few would miss by chance even for a second real cohort.",
        verdicts.to_string(),
        "",
        *[
            f"{group}\n" + rows.droplevel("group").round(3).to_string() + "\n"
            for group, rows in statistics.groupby(level="group", sort=False)
        ],
        "REAL-VS-REAL HALF-SPLIT NOISE FLOOR (KS, 200 SPLITS)",
        noise_floor.to_string(),
        "",
        "LABEL-SIGNAL TESTS (FIRST 16 HOURS ONLY)",
        label_spearman.round(4).to_string(),
        "AUC for TOptimal > 24 h (patient bootstrap 95% interval):",
        label_aucs.round(3).to_string(),
        (
            "Partly circular: synthetic air leak is built to meet the criteria at a resolution time taken "
            "from real patients, so an AUC above 0.5 is partly by construction."
        ),
        "",
        "REAL-VS-SYNTHETIC CLASSIFIER",
        f"Patient-level cross-validated AUC: {classifier_auc:.3f}; without X-ray counts: {signal_auc:.3f}",
        "Top patient-level absolute standardized drivers:\n" + classifier_drivers.round(4).to_string(),
        f"Six-hour window AUC (GroupKFold by patient): {window_auc:.3f}",
        "Top window-level absolute standardized drivers:\n" + window_drivers.round(4).to_string(),
        "",
        "POOLED READING DISTRIBUTIONS",
        pooled.round(3).to_string(),
        "",
        "POOLED READING CORRELATIONS",
        "Real:\n" + real_correlations.round(3).to_string(),
        "Synthetic:\n" + synthetic_correlations.round(3).to_string(),
        "",
        "MEAN WITHIN-PATIENT CORRELATIONS",
        "Real:\n" + real_patient_correlations.round(3).to_string(),
        "Synthetic:\n" + synthetic_patient_correlations.round(3).to_string(),
        "",
        "CXR SUMMARY",
    ]
    for name, summary in [("Real", real_cxr_stats), ("Synthetic", synthetic_cxr_stats)]:
        cxr_source = real_cxr if name == "Real" else synthetic_cxr
        hour_counts = cxr_source["EventDate"].dt.hour.value_counts(normalize=True).sort_index().round(3).to_dict()
        lines.extend([
            f"{name}: events per patient {format_stats(summary['events_per_patient'])}",
            f"{name}: patients with CXR {summary['patients_with_cxr']}; "
            f"events per CXR-positive patient {format_stats(summary['events_per_cxr_positive_patient'])}",
            f"{name}: first film hours from first flow reading {format_stats(summary['first_film_hours_from_first_flow'])}",
            f"{name}: inter-film gap hours {format_stats(summary['gap_hours'])}",
            f"{name}: unchanged between films {summary['persistence']}",
            f"{name}: grade mix {summary['grade_mix']}",
            f"{name}: CXR hour-of-day distribution {hour_counts}",
            f"{name}: films before flow start {summary['films_before_flow_start_share']:.3f}",
            f"{name}: films after flow end {summary['films_after_flow_end_share']:.3f}",
            f"{name}: Effusion grades above O {summary['effusion_above_O_count']}",
        ])
    lines.extend([
        "",
        "PATIENT PROFILE DISTANCE METHOD",
        "RMS distance across per-patient signal medians/means, duration, records, and TOptimal,",
        "standardized by the complete real-patient cohort; use as a similarity screen, not proof of copying.",
        "",
        "NEAREST-NEIGHBOR LEAKAGE BASELINE",
        "Real distances are leave-one-out; synthetic distances use the same complete real reference and scaling.",
        f"Complete profiles: {len(real_nearest)} real; {len(synthetic_nearest)} synthetic",
        nearest_summary.round(3).to_string(),
        (
            "Synthetic share below real 5th percentile: "
            f"{(synthetic_nearest < real_nearest.quantile(0.05)).mean():.3f}; "
            "median synthetic/real distance ratio: "
            f"{synthetic_nearest.median() / real_nearest.median():.3f}"
        ),
        "",
        "CLOSEST SYNTHETIC/REAL PATIENT PROFILES",
        closest.sort_values("standardized_rms_distance").head(10).round(3).to_string(),
        f"Exact matching three-signal flow traces: {len(exact_matches)}",
        "",
        f"Hourly median and 10th/90th percentile curves: {curve_path.name}",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(report_path.read_text(encoding="utf-8"))
    print(f"\nSaved report: {report_path}")
    print(f"Saved hourly curves: {curve_path}")
    return readme_results(
        panel, statistics, verdicts, toptimal_rows, never_met, agreement_text, held_out,
        label_spearman, label_aucs, classifier_auc, signal_auc, classifier_drivers, window_auc,
        pooled, real_correlations, synthetic_correlations, real_nearest, synthetic_nearest,
        len(exact_matches), len(real), len(synthetic), bootstrap_reps, seed,
    )


def markdown_table(frame, label):
    lines = [f"| {label} | " + " | ".join(map(str, frame.columns)) + " |"]
    lines.append("|---|" + "---:|" * len(frame.columns))
    for name, row in frame.iterrows():
        lines.append(f"| {name} | " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def readme_results(panel, statistics, verdicts, toptimal_rows, never_met, agreement_text, held_out,
                   spearman, aucs, patient_auc, signal_auc, drivers, window_auc, pooled, real_corr, synthetic_corr,
                   real_nearest, synthetic_nearest, exact_matches, real_count,
                   synthetic_count, repetitions, seed):
    """Build the README results section from the same objects as the report."""
    scale = pd.DataFrame({
        "Real (95% range)": [
            f"{row.real:.3g} ({row.real_95_low:.3g} to {row.real_95_high:.3g})"
            for row in panel.itertuples()
        ],
        "Synthetic": [f"{value:.3g}" for value in panel["synthetic"]],
        "In range": np.where(panel["inside"], "yes", "**no**"),
    }, index=panel.index)
    auc_text = "; ".join(
        f"{name.lower()} {row['AUC']:.3f} ({row['95_low']:.3f} to {row['95_high']:.3f})"
        for name, row in aucs.iterrows()
    )
    counts = statistics["verdict"].value_counts().reindex(["close", "fair", "off"], fill_value=0)
    misses = statistics[statistics["verdict"] != "close"].sort_values("verdict", ascending=False)
    miss_table = pd.DataFrame({
        "Real mean (95% range)": [
            f"{row.real_mean:.3g} ({row.real_95_low:.3g} to {row.real_95_high:.3g})"
            for row in misses.itertuples()
        ],
        "Synthetic mean": [f"{value:.3g}" for value in misses["synthetic_mean"]],
        "Real / synthetic median": [
            f"{row.real_median:.3g} / {row.synthetic_median:.3g}" for row in misses.itertuples()
        ],
        "Verdict": misses["verdict"].to_numpy(),
    }, index=[f"{group}: {name}" for group, name in misses.index])
    pair = ("AirLeakFlow", "LOWESSFluidOutput")
    return "\n".join([
        f"{real_count} real and {synthetic_count} synthetic patients, seed `{seed}`, "
        f"{repetitions} bootstrap resamples.",
        "",
        f"### All {len(statistics)} per-patient statistics",
        "",
        f"**{counts['close']} close, {counts['fair']} fair, {counts['off']} off.** *Close* means the average is "
        "inside the real 95% range and the spread across patients is not detectably different. *Fair* means "
        "one of the two holds, *off* means neither.",
        "",
        markdown_table(verdicts.rename(columns=str.capitalize), "Group"),
        "",
        "The ones that are not close:",
        "",
        markdown_table(miss_table, "Statistic"),
        "",
        "### Test on patients the generator did not see",
        "",
        "The generator was rebuilt from three quarters of the real patients and compared with the remaining "
        "quarter, 12 times. The second row compares real patients with real patients, which is the best score "
        "possible. X-rays are left out because only 15 real patients have them.",
        "",
        markdown_table(pd.DataFrame({
            "Close": held_out["close"].map("{:.0%}".format),
            "Fair": held_out["fair"].map("{:.0%}".format),
            "Off": held_out["off"].map("{:.0%}".format),
            "Mean KS distance": held_out["KS distance"].map("{:.3f}".format),
        }), "Held-out patients compared with"),
        "",
        "### Main scale and shape checks",
        "",
        markdown_table(scale, "Metric"),
        "",
        "- **Pooled KS distance to real (0 is identical):** "
        + ", ".join(f"`{name}` {value:.3f}" for name, value in pooled["KS"].items()) + ".",
        f"- **Pooled air-leak/fluid correlation:** real {real_corr.loc[pair]:.3f}, "
        f"synthetic {synthetic_corr.loc[pair]:.3f}.",
        "",
        "### Removal time and overall similarity",
        "",
        markdown_table(toptimal_rows.rename(columns=str.capitalize), "Stored `TOptimal`"),
        "",
        f"- **Never meet the full rule inside the recording:** real {never_met.loc['full rule', 'real']:.1%}, "
        f"synthetic {never_met.loc['full rule', 'synthetic']:.1%}.",
        f"- **Rule recomputed from the signals agrees with the stored label:** {agreement_text}.",
        "- **Spearman, first-16-hour mean air leak vs `TOptimal`:** "
        + ", ".join(
            f"{name.lower()} {row.iloc[0]:.3f} (n={int(row['n'])})" for name, row in spearman.iterrows()
        ) + ".",
        f"- **AUC for `TOptimal` > 24 h from the first 16 hours:** {auc_text}.",
        f"- **Telling real from synthetic (0.5 is indistinguishable):** whole patients {patient_auc:.3f}, "
        f"whole patients without X-ray counts {signal_auc:.3f}, "
        f"six-hour windows {window_auc:.3f}. Strongest patient-level drivers: "
        + ", ".join(f"`{name}`" for name in drivers.index[:3]) + ".",
        f"- **Nearest real patient:** median distance {synthetic_nearest.median():.3f} for synthetic patients "
        f"against {real_nearest.median():.3f} between real patients; "
        f"{(synthetic_nearest < real_nearest.quantile(0.05)).mean():.0%} of synthetic patients are closer than "
        f"the real 5th percentile. Exact copies of a real trace: {exact_matches}.",
    ])


def update_readme(readme_path, results):
    """Replace the text between the results markers."""
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    text = readme_path.read_text(encoding="utf-8")
    if start not in text or end not in text:
        raise ValueError(f"{readme_path.name} has no results markers")
    before, rest = text.split(start, 1)
    after = rest.split(end, 1)[1]
    readme_path.write_text(
        f"{before}{start}\n{results}\n{end}{after}", encoding="utf-8", newline="\n"
    )


def main():
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compare real and synthetic raw chest-tube tables.")
    parser.add_argument("--real-dir", type=Path, default=DEFAULT_REAL_DIR)
    parser.add_argument("--synthetic-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-reps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--update-readme", action="store_true", help="rewrite the README results section"
    )
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be at least 1")
    results = create_report(
        args.real_dir,
        args.synthetic_dir,
        args.output_dir,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
    )
    if args.update_readme:
        update_readme(repo_root / "README.md", results)


if __name__ == "__main__":
    main()