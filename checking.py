import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from synthetic_generation.tableFlow import (
    AIR_MEDIAN_TAIL_QUANTILE,
    DEFAULT_SEED,
    READING_INTERVAL_HOURS,
    SEVERITY_DURATION_CORRELATION,
    TARGET_JITTER_FRACTION,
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


def comparison_rows(real, synthetic):
    rows = []
    for metric in real.columns:
        reference = pd.to_numeric(real[metric], errors="coerce").dropna()
        generated = pd.to_numeric(synthetic[metric], errors="coerce").dropna()
        if reference.empty or generated.empty:
            continue
        reference_mean = reference.mean()
        synthetic_mean = generated.mean()
        percent_difference = (
            (synthetic_mean - reference_mean) / abs(reference_mean) * 100
            if reference_mean != 0
            else np.nan
        )
        rows.append({
            "metric": metric,
            "real_mean": reference_mean,
            "synthetic_mean": synthetic_mean,
            "percent_difference": percent_difference,
            "real_std": reference.std(),
            "synthetic_std": generated.std(),
            "KS": ks_2samp(reference, generated).statistic,
        })
    return pd.DataFrame(rows).set_index("metric")


def bootstrap_means(real, synthetic, repetitions, rng):
    rows = []
    for metric in real.columns:
        values = pd.to_numeric(real[metric], errors="coerce").dropna().to_numpy()
        generated = pd.to_numeric(synthetic[metric], errors="coerce").dropna()
        if values.size == 0 or generated.empty:
            continue
        draws = rng.choice(values, size=(repetitions, values.size), replace=True).mean(axis=1)
        lower, upper = np.quantile(draws, [0.025, 0.975])
        synthetic_mean = generated.mean()
        rows.append({
            "metric": metric,
            "real_bootstrap_95_low": lower,
            "real_bootstrap_95_high": upper,
            "synthetic_mean": synthetic_mean,
            "inside_95_range": lower <= synthetic_mean <= upper,
        })
    return pd.DataFrame(rows).set_index("metric")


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
    return {
        "events_per_patient": events_per_patient,
        "patients_with_cxr": int((events_per_patient > 0).sum()),
        "events_per_cxr_positive_patient": events_per_patient[events_per_patient > 0],
        "first_film_hours_from_first_flow": first_timing,
        "gap_hours": gap_hours,
        "persistence": persistence,
        "grade_mix": grade_mix,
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


def format_stats(series):
    return series.describe().round(2).to_dict()


def create_report(real_dir, synthetic_dir, output_dir, bootstrap_reps=500, seed=DEFAULT_SEED):
    real_flow, real_cxr, real_ct = load_tables(real_dir)
    synthetic_flow, synthetic_cxr, synthetic_ct = load_tables(synthetic_dir)
    real = per_patient_stats(real_flow, real_cxr, real_ct)
    synthetic = per_patient_stats(synthetic_flow, synthetic_cxr, synthetic_ct)
    comparisons = comparison_rows(real, synthetic)
    bootstrap = bootstrap_means(
        real,
        synthetic,
        bootstrap_reps,
        np.random.default_rng(seed),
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
        "TARGET DRAW AND SEVERITY MODEL",
        (
            f"Duration/TOptimal targets are paired across {paired_target_count} real flow/CT patients; "
            "larger synthetic cohorts include each pair once, then select extra bootstrap rows "
            "from 2,048 candidates to balance target means."
        ),
        (
            f"TOptimal and DurationGap receive cohort-centered Gaussian jitter at "
            f"{TARGET_JITTER_FRACTION:.0%} of their reference marginal standard deviations; "
            "TOptimal is rounded to whole hours."
        ),
        (
            f"DurationHours = max(17, TOptimal + DurationGap) + "
            f"{READING_INTERVAL_HOURS * 60:.0f} minutes for the exclusive flow endpoint."
        ),
        (
            f"Air-leak patient medians use a zero-inflated, two-lognormal fit split at the "
            f"{AIR_MEDIAN_TAIL_QUANTILE:.0%} positive-median quantile; generated severity ranks "
            f"are coupled to stay-duration ranks at {SEVERITY_DURATION_CORRELATION:.0%}."
        ),
        "",
        "PER-PATIENT METRICS",
        comparisons.round(3).to_string(),
        "",
        "REAL-PATIENT BOOTSTRAP RANGE FOR SYNTHETIC MEANS",
        bootstrap.round(3).to_string(),
        "",
        "POOLED READING DISTRIBUTIONS",
        pooled.round(3).to_string(),
        "",
        "WITHIN-PATIENT STEP STD AND LAG-1 AUTOCORRELATION",
        comparisons.loc[
            [metric for metric in comparisons.index if "step_std" in metric or "lag1_autocorrelation" in metric],
            ["real_mean", "synthetic_mean", "real_std", "synthetic_std", "KS"],
        ].round(3).to_string(),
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
        lines.extend([
            f"{name}: events per patient {format_stats(summary['events_per_patient'])}",
            f"{name}: patients with CXR {summary['patients_with_cxr']}; "
            f"events per CXR-positive patient {format_stats(summary['events_per_cxr_positive_patient'])}",
            f"{name}: first film hours from first flow reading {format_stats(summary['first_film_hours_from_first_flow'])}",
            f"{name}: inter-film gap hours {format_stats(summary['gap_hours'])}",
            f"{name}: unchanged between films {summary['persistence']}",
            f"{name}: grade mix {summary['grade_mix']}",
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
        f"Hourly median and 10th/90th percentile curves: {curve_path}",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(report_path.read_text(encoding="utf-8"))
    print(f"\nSaved report: {report_path}")
    print(f"Saved hourly curves: {curve_path}")
    return report_path, curve_path


def main():
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compare real and synthetic raw chest-tube tables.")
    parser.add_argument("--real-dir", type=Path, default=repo_root / "original_patient_statistics")
    scratch_dir = repo_root / "synthetic_generation" / "_scratch"
    parser.add_argument("--synthetic-dir", type=Path, default=scratch_dir)
    parser.add_argument("--output-dir", type=Path, default=scratch_dir)
    parser.add_argument("--bootstrap-reps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be at least 1")
    create_report(
        args.real_dir,
        args.synthetic_dir,
        args.output_dir,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()