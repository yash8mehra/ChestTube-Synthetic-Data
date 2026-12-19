"""
Plot AirLeakFlow, LOWESSFluidOutput, MeasuredPleuralPressure, CXR grade events,
and removal time (TOptimal) for a handful of sample patients.

SAMPLE PLOTS FOR THE SYNTHETIC PATIENTS
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import re
from pathlib import Path

import tableFlow

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
ORIGINAL_DIR = REPO_ROOT / "original_patient_statistics"

# Refresh the synthetic tables before loading them for plots and statistics.
tableFlow.export_csv_outputs(output_dir=str(BASE_DIR))

# Point these at your synthetic output folder
FLOW_PATH = BASE_DIR / "flow_pump_events.tab"
CXR_PATH = BASE_DIR / "cxr_events.tab"
CT_PATH = BASE_DIR / "ct_removal_time.tab"


def extract_patient_statistics(stats_path):
    patient_stats = {}
    current_patient = None
    current_feature = None
    feature_names = {
        "AirLeakFlow",
        "LOWESSFluidOutput",
        "MeasuredPleuralPressure",
    }

    with open(stats_path, encoding="utf-8") as stats_file:
        for line in stats_file:
            patient_match = re.match(r"Patient (.+)\s*$", line)
            if patient_match:
                current_patient = patient_match.group(1)
                patient_stats[current_patient] = {}
                current_feature = None
                continue

            if line.strip() in feature_names:
                current_feature = line.strip()
                continue

            if current_patient is None:
                continue

            metric_match = re.match(
                r"(Minimum|Median|Mean|Maximum):\s+([-+]?\d*\.?\d+)",
                line,
            )
            if metric_match and current_feature:
                metric, value = metric_match.groups()
                patient_stats[current_patient][f"{current_feature}.{metric}"] = float(value)
                continue

            other_match = re.match(
                r"(TOptimal|DurationHours|Flow records|CXR events):\s+([-+]?\d*\.?\d+)",
                line,
            )
            if other_match:
                metric, value = other_match.groups()
                patient_stats[current_patient][metric] = float(value)

    return patient_stats


def write_patient_statistics(flow, cxr, ct, patient_ids, stats_path):
    with open(stats_path, "w", encoding="utf-8") as stats_file:
        stats_file.write("PATIENT STATISTICS\n")
        stats_file.write("==================\n\n")
        stats_file.write(f"Number of patients: {len(patient_ids)}\n\n")

        for pid in patient_ids:
            pflow = flow[flow.StudyID == pid].sort_values("Timestamp")
            pcxr = cxr[cxr.StudyID == pid].sort_values("EventDate")
            prow = ct[ct.StudyID == pid]
            duration_hours = (
                (pflow["Timestamp"].max() - pflow["Timestamp"].min()).total_seconds() / 3600.0
                if not pflow.empty
                else None
            )
            t_optimal = prow["TOptimal"].iloc[0] if not prow.empty else None
            duration_line = (
                f"DurationHours: {duration_hours:.1f}\n"
                if duration_hours is not None
                else "DurationHours: N/A\n"
            )

            patient_stats = (
                f"Patient {pid}\n"
                f"{'=' * 60}\n\n"
                f"AirLeakFlow\n------------\n"
                f"Minimum:  {pflow['AirLeakFlow'].min():.2f}\n"
                f"Median:   {pflow['AirLeakFlow'].median():.2f}\n"
                f"Mean:     {pflow['AirLeakFlow'].mean():.2f}\n"
                f"Maximum:  {pflow['AirLeakFlow'].max():.2f}\n\n"
                f"LOWESSFluidOutput\n------------------\n"
                f"Minimum:  {pflow['LOWESSFluidOutput'].min():.2f}\n"
                f"Median:   {pflow['LOWESSFluidOutput'].median():.2f}\n"
                f"Mean:     {pflow['LOWESSFluidOutput'].mean():.2f}\n"
                f"Maximum:  {pflow['LOWESSFluidOutput'].max():.2f}\n\n"
                f"MeasuredPleuralPressure\n----------------------\n"
                f"Minimum:  {pflow['MeasuredPleuralPressure'].min():.2f}\n"
                f"Median:   {pflow['MeasuredPleuralPressure'].median():.2f}\n"
                f"Mean:     {pflow['MeasuredPleuralPressure'].mean():.2f}\n"
                f"Maximum:  {pflow['MeasuredPleuralPressure'].max():.2f}\n\n"
                f"Other Information\n-----------------\n"
                f"TOptimal:     {t_optimal}\n"
                f"{duration_line}"
                f"Flow records: {len(pflow)}\n"
                f"CXR events:   {len(pcxr)}\n\n"
            )
            stats_file.write(patient_stats)


def write_statistics_comparison(synthetic_path, original_path, output_path):
    synthetic = extract_patient_statistics(synthetic_path)
    original = extract_patient_statistics(original_path)
    metric_names = sorted(set().union(*(stats.keys() for stats in synthetic.values()), *(stats.keys() for stats in original.values())))
    rows = []

    for metric in metric_names:
        synthetic_values = [stats[metric] for stats in synthetic.values() if metric in stats]
        original_values = [stats[metric] for stats in original.values() if metric in stats]
        if not synthetic_values or not original_values:
            continue
        synthetic_mean = sum(synthetic_values) / len(synthetic_values)
        original_mean = sum(original_values) / len(original_values)
        difference = synthetic_mean - original_mean
        percent_difference = (difference / original_mean * 100) if original_mean else None
        rows.append((abs(difference), metric, synthetic_mean, original_mean, difference, percent_difference))

    rows.sort(reverse=True)
    with open(output_path, "w", encoding="utf-8") as report:
        report.write("MAIN PATIENT STATISTICS DIFFERENCES\n")
        report.write("===================================\n\n")
        report.write(f"Synthetic file: {synthetic_path.name}\n")
        report.write(f"Original file:  {original_path.name}\n")
        report.write(f"Synthetic patients: {len(synthetic)}\n")
        report.write(f"Original patients:  {len(original)}\n\n")
        report.write("Metrics are compared by mean across each file's patients.\n\n")
        report.write(f"{'Metric':<42}{'Synthetic':>14}{'Original':>14}{'Difference':>14}{'% Difference':>14}\n")
        report.write("-" * 98 + "\n")
        for _, metric, synthetic_mean, original_mean, difference, percent_difference in rows:
            percent_text = f"{percent_difference:,.1f}%" if percent_difference is not None else "N/A"
            report.write(
                f"{metric:<42}{synthetic_mean:>14,.2f}{original_mean:>14,.2f}"
                f"{difference:>14,.2f}{percent_text:>14}\n"
            )

    return output_path

N_PATIENTS = 5
GRADE_MAP = {"Z": 0, "O": 1, "T": 2, "TH": 3}

flow = pd.read_csv(FLOW_PATH, sep="\t")
cxr = pd.read_csv(CXR_PATH, sep="\t")
ct = pd.read_csv(CT_PATH, sep="\t")

flow["Timestamp"] = pd.to_datetime(flow["Timestamp"])
cxr["EventDate"] = pd.to_datetime(cxr["EventDate"])

stats_patient_ids = sorted(set(flow.StudyID) & set(cxr.StudyID) & set(ct.StudyID))
synthetic_stats_path = BASE_DIR / "patient_statistics.txt"
write_patient_statistics(flow, cxr, ct, stats_patient_ids, synthetic_stats_path)
comparison_path = BASE_DIR / "patient_statistics_differences.txt"
write_statistics_comparison(
    synthetic_stats_path,
    ORIGINAL_DIR / "Original_patient_statistics.txt",
    comparison_path,
)
print("statistics saved:", synthetic_stats_path)
print("differences saved:", comparison_path)

# Pick patients that have data in all three files and sample randomly across
# the full common cohort for the printed stats, while keeping the graph grid
# small and random instead of dominated by the longest stays.
common_ids = list(set(flow.StudyID) & set(cxr.StudyID) & set(ct.StudyID))

# Random sample for the printed console stats -- use every available patient so
# we get a realistic spread of durations, not just the longest stays.
stats_patient_ids = pd.Series(common_ids).sample(
    n=len(common_ids), random_state=None
).tolist()

# Smaller random sample for the actual graph grid
patient_ids = pd.Series(common_ids).sample(
    n=min(N_PATIENTS, len(common_ids)), random_state=None
).tolist()

fig, axes = plt.subplots(N_PATIENTS, 3, figsize=(16, 3.2 * N_PATIENTS), sharex=False)
if N_PATIENTS == 1:
    axes = axes.reshape(1, -1)

for pid in stats_patient_ids:
    pflow = flow[flow.StudyID == pid].sort_values("Timestamp")
    if pflow.empty:
        continue

    t_optimal = ct[ct.StudyID == pid]["TOptimal"].iloc[0] if not ct[ct.StudyID == pid].empty else None

    if not pflow.empty:
        duration_hours = (
            pflow["Timestamp"].max() - pflow["Timestamp"].min()
        ).total_seconds() / 3600.0
    else:
        duration_hours = None

    # Print statistics using all readings for this patient
    print(f"\nPatient {pid}")
    print(f"  DurationHours             {duration_hours:.1f}" if duration_hours is not None else "  DurationHours             N/A")

    print(
        f"  AirLeakFlow              "
        f"min: {pflow['AirLeakFlow'].min():.2f}  "
        f"median: {pflow['AirLeakFlow'].median():.2f}  "
        f"mean: {pflow['AirLeakFlow'].mean():.2f}  "
        f"max: {pflow['AirLeakFlow'].max():.2f}"
    )

    print(
        f"  LOWESSFluidOutput        "
        f"min: {pflow['LOWESSFluidOutput'].min():.2f}  "
        f"median: {pflow['LOWESSFluidOutput'].median():.2f}  "
        f"mean: {pflow['LOWESSFluidOutput'].mean():.2f}  "
        f"max: {pflow['LOWESSFluidOutput'].max():.2f}"
    )

    print(
        f"  MeasuredPleuralPressure  "
        f"min: {pflow['MeasuredPleuralPressure'].min():.2f}  "
        f"median: {pflow['MeasuredPleuralPressure'].median():.2f}  "
        f"mean: {pflow['MeasuredPleuralPressure'].mean():.2f}  "
        f"max: {pflow['MeasuredPleuralPressure'].max():.2f}"
    )

for row, pid in enumerate(patient_ids):
    pflow = flow[flow.StudyID == pid].sort_values("Timestamp")
    pcxr = cxr[cxr.StudyID == pid].sort_values("EventDate")
    prow = ct[ct.StudyID == pid]

    t_optimal = prow["TOptimal"].iloc[0] if not prow.empty else None

    removal_time = None
    if t_optimal is not None and not pflow.empty:
        removal_time = pflow["Timestamp"].iloc[0] + pd.Timedelta(hours=t_optimal)

    if not pflow.empty:
        duration_hours = (
            pflow["Timestamp"].max() - pflow["Timestamp"].min()
        ).total_seconds() / 3600.0
    else:
        duration_hours = None

    # Downsample only for plotting
    pflow_plot = pflow.iloc[::3]

    # --- Air leak flow ---
    ax = axes[row, 0]
    ax.plot(
        pflow_plot["Timestamp"],
        pflow_plot["AirLeakFlow"],
        color="tab:red",
        linewidth=0.8
    )
    ax.set_title(f"Synthetic Patient {pid} — Air Leak Flow")
    ax.set_ylabel("AirLeakFlow")

    if removal_time is not None:
        ax.axvline(
            removal_time,
            color="black",
            linestyle="--",
            linewidth=1,
            label=f"TOptimal ({t_optimal}h)"
        )
        ax.legend(fontsize=7)

    # --- Fluid output ---
    ax = axes[row, 1]
    ax.plot(
        pflow_plot["Timestamp"],
        pflow_plot["LOWESSFluidOutput"],
        color="tab:blue",
        linewidth=0.8
    )
    ax.set_title(f"Synthetic Patient {pid} — Fluid Output")
    ax.set_ylabel("LOWESSFluidOutput")

    if removal_time is not None:
        ax.axvline(
            removal_time,
            color="black",
            linestyle="--",
            linewidth=1
        )

    # --- Pressure + CXR grade events ---
    ax = axes[row, 2]
    ax.plot(
        pflow_plot["Timestamp"],
        pflow_plot["MeasuredPleuralPressure"],
        color="tab:green",
        linewidth=0.8
    )
    ax.set_ylabel("Pressure")
    ax.set_title(f"Synthetic Patient {pid} — Pressure + CXR events")

    if removal_time is not None:
        ax.axvline(
            removal_time,
            color="black",
            linestyle="--",
            linewidth=1
        )

    ax2 = ax.twinx()

    for grade_col, marker in [
        ("Effusion", "o"),
        ("PneumothoraxSize", "^"),
        ("SubcuEmphysema", "s")
    ]:
        vals = pcxr[grade_col].map(GRADE_MAP)

        ax2.scatter(
            pcxr["EventDate"],
            vals,
            marker=marker,
            s=25,
            label=grade_col,
            alpha=0.8
        )

    ax2.set_ylim(-0.5, 3.5)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(["Z", "O", "T", "TH"])

    if row == 0:
        ax2.legend(fontsize=6, loc="upper right")

    for a in axes[row]:
        a.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        a.tick_params(axis="x", rotation=45, labelsize=7)

plt.tight_layout()

plots_dir = BASE_DIR / "plots"
plots_dir.mkdir(exist_ok=True)
out_path = plots_dir / "synthetic_patient_flow_plots.png"
plt.savefig(out_path, dpi=140)

print("\nsaved:", out_path)
print("patients plotted:", patient_ids)