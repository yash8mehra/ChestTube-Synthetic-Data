
"""
Plot AirLeakFlow, LOWESSFluidOutput, MeasuredPleuralPressure, CXR grade events,
and removal time (TOptimal) for a handful of sample patients.

SAMPLE PLOTS FOR THE ORIGINAL PATIENTS
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

FLOW_PATH = BASE_DIR / "flow_pump_events.tab"
CXR_PATH = BASE_DIR / "cxr_events.tab"
CT_PATH = BASE_DIR / "ct_removal_time.tab"

N_GRAPH_PATIENTS = 6

GRADE_MAP = {"Z": 0, "O": 1, "T": 2, "TH": 3}

flow = pd.read_csv(FLOW_PATH, sep="\t")
cxr = pd.read_csv(CXR_PATH, sep="\t")
ct = pd.read_csv(CT_PATH, sep="\t")

flow["Timestamp"] = pd.to_datetime(flow["Timestamp"])
cxr["EventDate"] = pd.to_datetime(cxr["EventDate"])

# Pick patients that have data in all three files
common_ids = list(set(flow.StudyID) & set(cxr.StudyID) & set(ct.StudyID))

# Pick 6 completely random patients for graphs
graph_patient_ids = pd.Series(common_ids).sample(
    n=min(N_GRAPH_PATIENTS, len(common_ids)),
    random_state=None
).tolist()

# Pick all available patients randomly for statistics
stats_patient_ids = pd.Series(common_ids).sample(
    n=len(common_ids),
    random_state=None
).tolist()


# ============================================================
# PRINT STATISTICS FOR ALL AVAILABLE PATIENTS
# ============================================================

stats_path = BASE_DIR / "Original_patient_statistics.txt"

with open(stats_path, "w") as stats_file:

    stats_file.write("PATIENT STATISTICS\n")
    stats_file.write("==================\n\n")
    stats_file.write(f"Number of patients: {len(stats_patient_ids)}\n\n")

    for pid in stats_patient_ids:

        pflow = flow[flow.StudyID == pid].sort_values("Timestamp")
        pcxr = cxr[cxr.StudyID == pid].sort_values("EventDate")
        prow = ct[ct.StudyID == pid]

        if not pflow.empty:
            duration_hours = (
                pflow["Timestamp"].max() - pflow["Timestamp"].min()
            ).total_seconds() / 3600.0
        else:
            duration_hours = None

        t_optimal = prow["TOptimal"].iloc[0] if not prow.empty else None
        duration_line = (
            f"DurationHours: {duration_hours:.1f}\n"
            if duration_hours is not None
            else "DurationHours: N/A\n"
        )

        patient_stats = (
            f"Patient {pid}\n"
            f"{'=' * 60}\n\n"

            f"AirLeakFlow\n"
            f"------------\n"
            f"Minimum:  {pflow['AirLeakFlow'].min():.2f}\n"
            f"Median:   {pflow['AirLeakFlow'].median():.2f}\n"
            f"Mean:     {pflow['AirLeakFlow'].mean():.2f}\n"
            f"Maximum:  {pflow['AirLeakFlow'].max():.2f}\n\n"

            f"LOWESSFluidOutput\n"
            f"------------------\n"
            f"Minimum:  {pflow['LOWESSFluidOutput'].min():.2f}\n"
            f"Median:   {pflow['LOWESSFluidOutput'].median():.2f}\n"
            f"Mean:     {pflow['LOWESSFluidOutput'].mean():.2f}\n"
            f"Maximum:  {pflow['LOWESSFluidOutput'].max():.2f}\n\n"

            f"MeasuredPleuralPressure\n"
            f"----------------------\n"
            f"Minimum:  {pflow['MeasuredPleuralPressure'].min():.2f}\n"
            f"Median:   {pflow['MeasuredPleuralPressure'].median():.2f}\n"
            f"Mean:     {pflow['MeasuredPleuralPressure'].mean():.2f}\n"
            f"Maximum:  {pflow['MeasuredPleuralPressure'].max():.2f}\n\n"

            f"Other Information\n"
            f"-----------------\n"
            f"TOptimal:     {t_optimal}\n"
            f"{duration_line}"
            f"Flow records: {len(pflow)}\n"
            f"CXR events:   {len(pcxr)}\n\n"
        )

        # Print to console
        print(patient_stats)

        # Write to text file
        stats_file.write(patient_stats)


# ============================================================
# GRAPH 6 RANDOM PATIENTS
# ============================================================

fig, axes = plt.subplots(
    len(graph_patient_ids),
    3,
    figsize=(16, 3.2 * len(graph_patient_ids)),
    sharex=False
)

if len(graph_patient_ids) == 1:
    axes = axes.reshape(1, -1)


for row, pid in enumerate(graph_patient_ids):

    pflow = flow[flow.StudyID == pid].sort_values("Timestamp")
    pcxr = cxr[cxr.StudyID == pid].sort_values("EventDate")
    prow = ct[ct.StudyID == pid]

    t_optimal = prow["TOptimal"].iloc[0] if not prow.empty else None

    removal_time = None

    if t_optimal is not None and not pflow.empty:
        removal_time = (
            pflow["Timestamp"].iloc[0]
            + pd.Timedelta(hours=t_optimal)
        )


    # --- Air leak flow ---
    ax = axes[row, 0]

    ax.plot(
        pflow["Timestamp"],
        pflow["AirLeakFlow"],
        color="tab:red",
        linewidth=0.8
    )

    ax.set_title(f"Patient {pid} — Air Leak Flow")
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
        pflow["Timestamp"],
        pflow["LOWESSFluidOutput"],
        color="tab:blue",
        linewidth=0.8
    )

    ax.set_title(f"Patient {pid} — Fluid Output")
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
        pflow["Timestamp"],
        pflow["MeasuredPleuralPressure"],
        color="tab:green",
        linewidth=0.8
    )

    ax.set_ylabel("Pressure")
    ax.set_title(f"Patient {pid} — Pressure + CXR events")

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

        a.xaxis.set_major_formatter(
            mdates.DateFormatter("%m-%d")
        )

        a.tick_params(
            axis="x",
            rotation=45,
            labelsize=7
        )


plt.tight_layout()

out_path = BASE_DIR / "patient_flow_plots.png"

plt.savefig(
    out_path,
    dpi=140
)

print("\nsaved:", out_path)
print("statistics saved:", stats_path)
print("patients plotted:", graph_patient_ids)
print("patients in statistics:", len(stats_patient_ids))

