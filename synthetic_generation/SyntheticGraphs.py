"""
Generate the synthetic tables, a per-patient text summary, and full-resolution
plots of five synthetic patients. The matching plot of real patients is
original_patient_statistics/patient_flow_plots.png.
"""
import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import tableFlow

GRADE_MAP = {"Z": 0, "O": 1, "T": 2, "TH": 3}


def select_patient_percentiles(flow, n=5):
    """Pick patients at evenly spread percentiles of stay length."""
    durations = flow.groupby("StudyID")["Timestamp"].agg(
        lambda values: (values.max() - values.min()).total_seconds() / 3600.0
    )
    sorted_ids = durations.sort_values().index.tolist()
    positions = [round((2 * i + 1) / (2 * n) * (len(sorted_ids) - 1)) for i in range(n)]
    return [sorted_ids[position] for position in positions]


def write_patient_statistics(flow, cxr, ct, weights, patient_ids, stats_path):
    lines = ["PATIENT STATISTICS", "==================", "",
             f"Number of patients: {len(patient_ids)}", ""]
    for pid in patient_ids:
        pflow = flow[flow["StudyID"] == pid].sort_values("Timestamp")
        pcxr = cxr[cxr["StudyID"] == pid].sort_values("EventDate")
        prow = ct[ct["StudyID"] == pid]
        duration = ((pflow["Timestamp"].max() - pflow["Timestamp"].min()).total_seconds() / 3600
                    if not pflow.empty else None)
        t_optimal = prow["TOptimal"].iloc[0] if not prow.empty else None
        lines.extend([
            f"Patient {pid}", "=" * 60, "",
            "AirLeakFlow", "------------",
            f"Minimum:  {pflow['AirLeakFlow'].min():.2f}",
            f"Median:   {pflow['AirLeakFlow'].median():.2f}",
            f"Mean:     {pflow['AirLeakFlow'].mean():.2f}",
            f"Maximum:  {pflow['AirLeakFlow'].max():.2f}", "",
            "LOWESSFluidOutput", "------------------",
            f"Minimum:  {pflow['LOWESSFluidOutput'].min():.2f}",
            f"Median:   {pflow['LOWESSFluidOutput'].median():.2f}",
            f"Mean:     {pflow['LOWESSFluidOutput'].mean():.2f}",
            f"Maximum:  {pflow['LOWESSFluidOutput'].max():.2f}", "",
            "MeasuredPleuralPressure", "----------------------",
            f"Minimum:  {pflow['MeasuredPleuralPressure'].min():.2f}",
            f"Median:   {pflow['MeasuredPleuralPressure'].median():.2f}",
            f"Mean:     {pflow['MeasuredPleuralPressure'].mean():.2f}",
            f"Maximum:  {pflow['MeasuredPleuralPressure'].max():.2f}", "",
            "Other Information", "-----------------",
            f"Sex, weight:  {weights.at[pid, 'Sex']}, {weights.at[pid, 'WeightKg']} kg",
            f"TOptimal:     {t_optimal}",
            f"DurationHours: {duration:.1f}" if duration is not None else "DurationHours: N/A",
            f"Flow records: {len(pflow)}",
            f"CXR events:   {len(pcxr)}", "",
        ])
    stats_path.write_text("\n".join(lines), encoding="utf-8")


def plot_patient_grid(flow, cxr, ct, patient_ids, title_prefix, output_path):
    if not patient_ids:
        raise ValueError("At least one patient is required for plotting")
    fig, axes = plt.subplots(len(patient_ids), 3, figsize=(16, 3.2 * len(patient_ids)), sharex=False)
    if len(patient_ids) == 1:
        axes = axes.reshape(1, -1)

    for row, pid in enumerate(patient_ids):
        pflow = flow[flow["StudyID"] == pid].sort_values("Timestamp")
        pcxr = cxr[cxr["StudyID"] == pid].sort_values("EventDate")
        prow = ct[ct["StudyID"] == pid]
        t_optimal = prow["TOptimal"].iloc[0] if not prow.empty else None
        removal_time = (pflow["Timestamp"].iloc[0] + pd.Timedelta(hours=t_optimal)
                        if t_optimal is not None and not pflow.empty else None)

        signal_specs = [
            ("AirLeakFlow", "Air Leak Flow", "tab:red"),
            ("LOWESSFluidOutput", "Fluid Output", "tab:blue"),
            ("MeasuredPleuralPressure", "Pressure", "tab:green"),
        ]
        for column, (signal, label, color) in enumerate(signal_specs):
            ax = axes[row, column]
            ax.plot(pflow["Timestamp"], pflow[signal], color=color, linewidth=0.8)
            ax.set_title(f"{title_prefix} Patient {pid} - {label}")
            ax.set_ylabel(signal)
            if removal_time is not None:
                ax.axvline(removal_time, color="black", linestyle="--", linewidth=1)

        pressure_ax = axes[row, 2]
        cxr_ax = pressure_ax.twinx()
        offsets = {"Effusion": -0.08, "PneumothoraxSize": 0.0, "SubcuEmphysema": 0.08}
        for grade_col, marker, color in [
            ("Effusion", "o", "tab:purple"),
            ("PneumothoraxSize", "^", "tab:orange"),
            ("SubcuEmphysema", "s", "tab:brown"),
        ]:
            cxr_ax.scatter(
                pcxr["EventDate"],
                pcxr[grade_col].map(GRADE_MAP) + offsets[grade_col],
                marker=marker, s=25, alpha=0.8, color=color, label=grade_col,
            )
        cxr_ax.set_ylim(-0.5, 3.5)
        cxr_ax.set_yticks([0, 1, 2, 3])
        cxr_ax.set_yticklabels(["Z", "O", "T", "TH"])
        cxr_ax.set_ylabel("CXR grade")
        if row == 0:
            cxr_ax.legend(fontsize=6, loc="upper right")

        axis_times = pcxr["EventDate"].tolist()
        if not pflow.empty:
            axis_times.extend([pflow["Timestamp"].iloc[0], pflow["Timestamp"].iloc[-1]])
        if removal_time is not None:
            axis_times.append(removal_time)
        if axis_times:
            x_min, x_max = min(axis_times), max(axis_times)
            padding = max((x_max - x_min) * 0.04, pd.Timedelta(hours=1))
            for ax in axes[row]:
                ax.set_xlim(x_min - padding, x_max + padding)
        for ax in axes[row]:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %Hh"))
            ax.tick_params(axis="x", rotation=45, labelsize=7)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic data and sample plots.")
    parser.add_argument("--seed", type=int, default=tableFlow.DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=tableFlow.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--real-dir", type=Path, default=tableFlow.DEFAULT_REAL_DIR)
    args = parser.parse_args()

    base_dir = args.output_dir.resolve()
    tableFlow.export_csv_outputs(output_dir=base_dir, seed=args.seed, real_dir=args.real_dir)

    synthetic_flow = pd.read_csv(base_dir / "flow_pump_events.tab", sep="\t", dtype={"StudyID": str}, parse_dates=["Timestamp"])
    synthetic_cxr = pd.read_csv(base_dir / "cxr_events.tab", sep="\t", dtype={"StudyID": str}, parse_dates=["EventDate"])
    synthetic_ct = pd.read_csv(base_dir / "ct_removal_time.tab", sep="\t", dtype={"StudyID": str})
    weights = pd.read_csv(base_dir / "patient_weights.tab", sep="\t", dtype={"StudyID": str}).set_index("StudyID")

    synthetic_ids = set(synthetic_flow["StudyID"]) & set(synthetic_cxr["StudyID"]) & set(synthetic_ct["StudyID"])
    stats_ids = sorted(synthetic_ids)
    write_patient_statistics(
        synthetic_flow, synthetic_cxr, synthetic_ct, weights, stats_ids,
        base_dir / "patient_statistics.txt",
    )

    synthetic_plot_ids = select_patient_percentiles(
        synthetic_flow[synthetic_flow["StudyID"].isin(synthetic_ids)], n=5
    )
    plot_patient_grid(
        synthetic_flow, synthetic_cxr, synthetic_ct, synthetic_plot_ids,
        "Synthetic", base_dir / "plots" / "synthetic_patient_flow_plots.png",
    )
    print("saved plot:", base_dir / "plots" / "synthetic_patient_flow_plots.png")


if __name__ == "__main__":
    main()
