# Chest tube synthetic data

I built a small Python project that generates synthetic post-thoracic-surgery chest-tube monitoring data: air-leak flow, fluid output, pleural pressure, CXR events, and removal timing. It uses my professor's real tables as reference and includes a script to compare the generated cohort with those data. The checks describe similarity to this reference, not proof that the synthetic cohort is clinically representative.

## Repository layout

```text
.
├── .gitignore                                      - Local files and caches to ignore
├── README.md                                       - Project notes and run instructions
├── checking.py                                     - Real-versus-synthetic comparison
├── original_patient_statistics/                    - Professor-provided reference data and saved plots
│   ├── flow_pump_events.tab                        - Professor-provided flow reference
│   ├── cxr_events.tab                              - Professor-provided CXR reference
│   ├── ct_removal_time.tab                         - Professor-provided TOptimal reference
│   ├── Patient_Plots.py                            - Original-data plotting script
│   ├── patient_flow_plots.png                      - Saved original-data plots
│   ├── Original_patient_statistics.txt             - Original cohort text summary
│   └── patient_statistics.txt                      - Another original cohort text summary
└── synthetic_generation/                            - Synthetic-data generator and run outputs
    ├── tableFlow.py                                - Synthetic tables and removal outputs
    ├── SyntheticGraphs.py                          - Synthetic tables, patient summary, and plots
    └── _scratch/                                   - Current generated and comparison outputs
        ├── flow_pump_events.tab                    - Synthetic 10-minute signal records
        ├── cxr_events.tab                          - Synthetic CXR events and grades
        ├── ct_removal_time.tab                     - Synthetic patient TOptimal values
        ├── patient_statistics.txt                  - Summary for 100 synthetic patients
        ├── comparison_report.txt                   - Latest saved comparison results
        ├── comparison_hourly_curves.csv             - Hourly comparison quantiles
        ├── plots/                                   - Synthetic patient charts
        │   └── synthetic_patient_flow_plots.png     - Saved synthetic plots
        └── removal/                                 - Hourly and patient-level removal outputs
            ├── removal_predictions.csv              - Patient-level removal outcomes
            ├── hourly_removal_decisions.csv         - Hourly removal-rule checks
            ├── hourly_feature_summary.csv            - Grouped hourly feature summaries
            └── force_no_removal_report.csv           - Count of forced no-removal patients
```

## Data files

The `.tab` files are tab-separated. `StudyID` identifies a patient.

| File | Columns and meaning |
|---|---|
| `flow_pump_events.tab` | `StudyID`; `Timestamp`; `MeasuredPleuralPressure`; `AirLeakFlow`; `LOWESSFluidOutput` (cumulative fluid output). Synthetic readings use a nominal 10-minute grid; 3% of interior readings may be omitted, while endpoints are retained. |
| `cxr_events.tab` | `StudyID`; `EventDate`; and the categorical grades `Effusion`, `PneumothoraxSize`, and `SubcuEmphysema`. Grade codes are `Z`, `O`, `T`, and `TH`; plots map these to 0, 1, 2, and 3. |
| `ct_removal_time.tab` | `StudyID` and `TOptimal`, the patient's target removal time in hours. |

`removal/` contains generated removal-rule records:

| File | Columns and meaning |
|---|---|
| `removal_predictions.csv` | Patient, surgery start, duration, profile, removal time/hour, removed flag, recorded removal probability, hours until removal, forced-no-removal flag, and `TOptimal`. |
| `hourly_removal_decisions.csv` | Patient/hour/time/profile; last-8-hour air-leak maximum, fluid-output rate, and pressure mean; pressure, flow-criteria, and CXR-valid flags; recorded probability and removal decision. |
| `hourly_feature_summary.csv` | `Hour`, `Feature`, `Group`, `Mean`, and `Std` for hourly summaries. |
| `force_no_removal_report.csv` | `ForceNoRemovalCount`, the number of patients forced to remain unremoved. |

The two text summaries in `original_patient_statistics/` cover 15 patients each; they are not full-cohort raw-data comparisons. The generated `patient_statistics.txt` summarizes all 100 synthetic patients. The saved comparison report and hourly-curves CSV are produced by `checking.py`.

## Setup and running

The commands below were tested with Python 3.14.3 from the repository root. The code imports `numpy`, `pandas`, `scipy`, and `matplotlib`; it also uses Python's standard library. There is no dependency manifest or declared minimum Python version in the repository.

To generate the tables, patient summary, and plots, run:

```powershell
python synthetic_generation\SyntheticGraphs.py --seed 20240601 --output-dir synthetic_generation\_scratch
```

`SyntheticGraphs.py` calls the table generator as part of its run. If you only want the tables and removal outputs, use this instead:

```powershell
python synthetic_generation\tableFlow.py --seed 20240601 --output-dir synthetic_generation\_scratch
```

Do not run both generator commands in sequence unless you intentionally want to regenerate the same seeded data twice. Then compare the generated tables with the professor-provided reference:

```powershell
python checking.py --real-dir original_patient_statistics --synthetic-dir synthetic_generation\_scratch --output-dir synthetic_generation\_scratch --bootstrap-reps 500 --seed 20240601
```

The relevant `checking.py` flags are `--real-dir`, `--synthetic-dir`, `--output-dir`, `--bootstrap-reps`, and `--seed`. The generator and checker default to seed `20240601`; using the same seed and inputs makes a run repeatable. Generated tables, plots, summaries, removal CSVs, and comparison files go under `synthetic_generation\_scratch\`. The comparison writes `comparison_report.txt` and `comparison_hourly_curves.csv`. The commands above were verified with an isolated temporary output folder so the saved `_scratch` results were not overwritten.

## How the generator works

For duration and `TOptimal`, the generator starts with the 78 real patients who have both flow and removal-time data. It pairs each patient's `TOptimal` with their flow duration, derives the duration gap, and adds cohort-centered Gaussian jitter at 5% of each reference marginal standard deviation. For cohorts larger than 78, it uses each pair once and selects extra pairs to balance the target means. `TOptimal` is rounded to whole hours; duration is `max(17, TOptimal + DurationGap)` plus one 10-minute interval for the exclusive flow endpoint. These targets therefore come from the reference data and are not independently generated.

Air-leak patient medians are drawn from a zero-inflated two-lognormal fit split at the 95th percentile of positive real medians. Patient severity ranks are coupled to duration ranks at 30%, and severity also scales fluid output. The signals are generated rather than copied as complete real traces. Air leak is clipped to 0-6000, cumulative fluid output to 0-5000, and pressure to 0.50-5.50.

Synthetic CXR schedules start about 4.4 hours before the first flow reading, then usually follow a daily schedule near 04:30 with timing variation. The generator sometimes inserts a 40-110-hour gap or an extra film. Grades persist between films most of the time (stay probabilities are 0.95 for effusion and 0.78 for the other two fields); changes move to an adjacent grade.

Removal candidates start no earlier than `TOptimal`. The rule checks the last 8 hours for an air-leak maximum of at most 3000, fluid output rate of at most 40, and positive pressure. The latest earlier CXR must have effusion and pneumothorax grades no higher than `O`; if there is no earlier CXR, that check passes. The first eligible hour is selected. An hour-dependent removal probability is recorded but is not sampled to choose the time. Durations of at least 400 hours are forced to no removal. The default random seed is `20240601`; `--seed` changes it.

## How I checked it

`checking.py` reports per-patient statistics and synthetic-mean bootstrap ranges resampled from real patients. It also checks pooled signal distributions, within-patient step variability and lag-1 autocorrelation, pooled and within-patient correlations, CXR coverage/timing/gaps/grade mix/persistence, and a nearest-neighbor leakage baseline. The nearest-neighbor measure is a similarity screen, not proof of copying or realism.

The table below quotes the latest saved report, `synthetic_generation/_scratch/comparison_report.txt` (seed `20240601`, 500 bootstrap resamples). “In range” means only that the synthetic mean is inside the report's 95% real-patient bootstrap range.

| Metric | Real mean | Synthetic mean | Real-patient bootstrap 95% range for synthetic mean | Result |
|---|---:|---:|---:|---|
| DurationHours | 56.019 | 56.405 | [45.499, 67.907] | In range |
| Flow records per patient | 326.937 | 328.690 | [270.250, 388.918] | In range |
| TOptimal | 46.026 | 46.070 | [34.292, 59.676] | In range; target is reference-derived |
| AirLeakFlow.max | 466.058 | 204.454 | [248.286, 729.652] | Outside |
| AirLeakFlow.first | 148.378 | 88.149 | [89.766, 216.091] | Outside |
| LOWESSFluidOutput.mean | 273.796 | 269.392 | [209.090, 369.733] | In range |
| MeasuredPleuralPressure.mean | 1.166 | 1.124 | [1.083, 1.269] | In range |
| AirLeakFlow.step_std | 30.981 | 18.884 | [18.026, 45.706] | In range, close to lower bound |
| MeasuredPleuralPressure.max | 1.947 | 1.812 | [1.793, 2.101] | In range, close to lower bound |
| MeasuredPleuralPressure.lag1_autocorrelation | 0.667 | 0.706 | [0.618, 0.712] | In range, close to upper bound |
| CXR events per cohort patient | 0.886 | 2.820 | [0.398, 1.443] | Outside |

The report's three bootstrap-range failures are `AirLeakFlow.max`, `AirLeakFlow.first`, and `CXR events`. The report does not define a separate “near-pass” category; the three in-range rows marked close above are near a boundary. Pooled AirLeakFlow/LOWESSFluidOutput correlation is 0.714 real and 0.637 synthetic. For the leakage baseline, the median synthetic-to-real nearest-distance ratio is 1.567, the synthetic share below the real 5th percentile is 0.010, and exact three-signal matches are 0.

## Limitations

- The real reference has 79 patients with flow data, 78 with removal times, and 15 with CXR records. Those CXR patients are IDs 775, 776, 778, 780, 782, 783, 784, 785, 786, 788, 789, 790, 791, 792, and 814; their films run from 2019-01-02 to 2019-02-17. This looks like one collection batch, possibly a collection window rather than clinical need, but that is not confirmed. Synthetic data has CXR for every patient, so overall CXR event counts are not directly comparable.
- Duration and `TOptimal` are based on paired real patients plus jitter. Their similarity to the real cohort is by construction, not evidence of independent generation.
- The latest report's bootstrap-range failures and closest in-range results are listed above. The comparison does not set pass/fail thresholds for every pooled or within-patient diagnostic.
- In the inspected plots, synthetic fluid output looks smoother than the real traces, which often stay flat and then jump and commonly start at 0.
- The generator has hard caps: air leak 6000, fluid output 5000, and pressure floor/ceiling 0.50/5.50. Synthetic effusion includes `T` and `TH` (0.025 and 0.004 of grades in the report); real effusion in this sample has only `Z` and `O`.
- Synthetic dates are arbitrary and fall in 2026.
- The old `patient_statistics_differences.txt` is no longer in the repository. Its historical comparison used summaries for 100 synthetic patients and only 15 original patients, so it was not a valid raw-table cohort comparison. The original summary file itself covers only 15 patients.

## Next steps

- Tune air-leak maxima and first readings against a larger real reference.
- Make synthetic fluid traces better reflect long flat periods and abrupt changes.
- Check whether the effusion grade difference persists in a broader real CXR cohort, and model missing CXR coverage.
- Validate duration and `TOptimal` generation on independent patients instead of relying on paired reference targets.
