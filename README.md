# Chest tube synthetic data

I built a small Python project that generates synthetic post-thoracic-surgery chest-tube monitoring data: air-leak flow, fluid output, pleural pressure, chest X-ray (CXR) events, and removal timing. It uses my professor's real tables as reference and includes a script that compares the generated cohort with them.

**Read this before using the data.** Every checked quantity was tuned on the same 79 real patients it is compared with. Stay length, `TOptimal` and air-leak resolution time are resampled from those patients with small random changes, so they match by construction. The checks show similarity to this reference, not that the synthetic cohort is clinically representative.

## Repository layout

```text
.
├── README.md
├── checking.py                      - Real-versus-synthetic comparison
├── original_patient_statistics/     - Professor-provided reference data, with real sample plots
└── synthetic_generation/
    ├── tableFlow.py                 - Generator for the tables and removal outputs
    ├── SyntheticGraphs.py           - Runs the generator, then adds a summary and plots
    └── synthetic_data/              - The current synthetic dataset
        ├── flow_pump_events.tab     - 10-minute signal readings
        ├── cxr_events.tab           - CXR events and grades
        ├── ct_removal_time.tab      - TOptimal for each patient
        ├── patient_weights.tab      - Sex and body weight for each patient
        ├── patient_statistics.txt   - Text summary of each patient
        ├── comparison_report.txt    - Full comparison with the real patients
        ├── comparison_hourly_curves.csv
        ├── plots/                   - Five sample synthetic patients
        └── removal/                 - Removal rule applied hour by hour
```

## Running it

Tested with Python 3.14.3. Install the packages once:

```powershell
python -m pip install numpy pandas scipy scikit-learn matplotlib
```

Generate the tables, summary and plots:

```powershell
python synthetic_generation\SyntheticGraphs.py
```

Compare them with the real patients and refresh the results section below:

```powershell
python checking.py --update-readme
```

`tableFlow.py` can be run alone for just the tables. Everything defaults to seed `20240601` (`DEFAULT_SEED` in `tableFlow.py`) and to `synthetic_generation\synthetic_data`; `--seed` and `--output-dir` change that.

## Data files

The `.tab` files are tab-separated, and `StudyID` identifies a patient.

| File | Columns and meaning |
|---|---|
| `flow_pump_events.tab` | `StudyID`, `Timestamp`, `MeasuredPleuralPressure`, `AirLeakFlow` (mL/min), `LOWESSFluidOutput` (cumulative volume). Readings are 10 minutes apart, with about 0.5% missing and one patient with a multi-day gap. |
| `cxr_events.tab` | `StudyID`, `EventDate`, and the grades `Effusion`, `PneumothoraxSize` and `SubcuEmphysema`, coded `Z`, `O`, `T`, `TH`. |
| `ct_removal_time.tab` | `StudyID` and `TOptimal`, the optimal removal time in hours. |
| `patient_weights.tab` | `StudyID`, `Sex` and `WeightKg`. Synthetic only; the real tables have no weights. |
| `removal/removal_predictions.csv` | One row per patient. `Removed` is false when the recording ends before `TOptimal`. `HoursUntilRemoval` counts from the first reading. |
| `removal/hourly_removal_decisions.csv` | The last 8 hours of air leak and pressure, the last 24 hours of fluid, and whether the flow and CXR criteria pass. |
| `removal/hourly_feature_summary.csv` | Hourly mean and standard deviation, split by removed and not removed. |

`RemovalProbability` is a fixed descriptive number for each hour. It does not decide anything.

## How the generator works

1. **Pick a profile.** Each synthetic patient starts from one real patient's stay length, `TOptimal`, air-leak resolution time, median air leak and starting fluid, all but the 24-hour labels and zeros slightly changed. With 100 patients, each of the 78 usable real profiles appears once and 22 appear again.
2. **Draw the signals.**
   - *Air leak:* an uneven decline with pauses until the resolution time, then a low level that fades slowly, with stretches of exact zeros and occasional later bursts. Some patients never show more than a trace. Burst sizes do not depend on how severe the patient is.
   - *Fluid:* flat runs, sometimes one long standstill, gradual starts and stops, rare jumps and small dips. How often the volume stands still, and whether output comes early or late, varies by patient. The daily rate is borrowed from one of the three real patients most alike in stay length and air leak.
   - *Pressure:* a slow drift plus faster noise, using one real patient's level and variability, picked separately from the profile. On average it is slightly higher while fluid is draining and rises a little over the stay, which gives the weak link with fluid seen in the real data. Some readings repeat, and a few long stays get a slow high plateau.
3. **Draw a sex and body weight.** See the body weight section below.
4. **Draw the X-rays.** One early film, then near-daily morning films that can continue after the recording ends. When the real label is later than the air-leak resolution, a `T` or `TH` finding delays removal until a clearing film. In the real sample, such findings after the first film appear only in three patients with long stays. Effusions are rare and clear again.
5. **Check the label.** The removal rule runs on the finished signals with the patient's own weight, and the patient is redrawn until the result agrees with the profile.

Large values bend smoothly toward a limit instead of being cut off: about 1.2 times the real maximum for air leak (6,600) and fluid (4,150), and 5.0 for pressure, because the real sensor saturates at 4.91. Pressure cannot go below -0.3 (real minimum -0.11), and fluid cannot rise by more than 180 between two readings (real maximum 150).

### Why air leak suddenly drops to near zero

That is how the real patients behave. In the 30 real patients whose leak settles after the first 8 hours, the median reading in the 3 hours before the last one above 30 mL/min is about 19, and it is below 5 within about 45 minutes for half of those resolving in the first day. Real patients 799, 802, 831, 836 and 842 show it clearly. The rule also needs 8 hours at or below 30 mL/min, so any patient who starts with a larger leak must drop below that level before removal. The report's "Air-leak drop" group compares it directly.

### Body weight

The real tables and the paper give no weights, so these are educated guesses. Men average 84.1 kg and women 70.9 kg, the measured averages for Canadians aged 60 to 79 in the [Canadian Health Measures Survey](https://www150.statcan.gc.ca/n1/pub/82-623-x/82-623-x2010002-eng.pdf), because the paper's patients had lung surgery in Ottawa. I took those averages from search results, since the site blocked direct access to the tables. The even split between men and women, the 19% spread and the 42 to 150 kg limits are my own estimates. Weight changes only the fluid limit; no link between weight and fluid output is assumed.

The 5 mL per kg limit itself comes from the paper, and a [small randomized trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC9160124/) of 80 lobectomy patients also used it.

When the rule is checked on the real patients, their weights are drawn at random 20 times and the results are averaged.

### Removal rule

From Klement et al. (2022), section 3.1. All must hold:

- Air leak of at most 30 mL/min for at least 8 hours.
- Fluid of at most 5 mL per kg of body weight in 24 hours. Every synthetic patient has their own weight, so the limit differs: 325 mL at 65 kg, 450 mL at 90 kg.
- Pneumothorax, effusion and subcutaneous emphysema no worse than small or mild on the latest CXR. The code reads this as grade `Z` or `O`.

`TOptimal` is the first time this holds, and never less than 24 hours. A few real labels are 21 to 23 hours; the synthetic ones keep those values, and the check treats them as 24. Labels later than the end of the recording are kept, as in the real table.

## Results

This section is written by `python checking.py --update-readme`. The full report is `synthetic_generation/synthetic_data/comparison_report.txt`.

<!-- results:start -->
79 real and 100 synthetic patients, seed `20240601`, 500 bootstrap resamples.

### All 85 per-patient statistics

**75 close, 9 fair, 1 off.** *Close* means the average is inside the real 95% range and the spread across patients is not detectably different. *Fair* means one of the two holds, *off* means neither.

| Group | Close | Fair | Off |
|---|---:|---:|---:|
| Stay | 4 | 2 | 0 |
| Air leak | 24 | 0 | 1 |
| Fluid | 16 | 2 | 0 |
| Pressure | 12 | 3 | 0 |
| Links between signals | 2 | 1 | 0 |
| Air-leak drop | 5 | 1 | 0 |
| X-ray | 12 | 0 | 0 |

The ones that are not close:

| Statistic | Real mean (95% range) | Synthetic mean | Real / synthetic median | Verdict |
|---|---:|---:|---:|---:|
| Air leak: Autocorrelation, 6 h | 0.179 (0.123 to 0.235) | 0.107 | 0.0934 / 0.0301 | off |
| Stay: Missing readings, share | 0.0226 (0.00213 to 0.0573) | 0.0105 | 0 / 0.00403 | fair |
| Stay: First time air leak is settled, h | 17.8 (13.8 to 22.3) | 16.4 | 8.02 / 8 | fair |
| Fluid: Longest flat run, h | 7.43 (5.68 to 9.44) | 5.51 | 3.5 / 4.17 | fair |
| Fluid: Step autocorrelation, 1 h | 0.258 (0.196 to 0.332) | 0.231 | 0.128 / 0.171 | fair |
| Pressure: Minimum | 0.746 (0.667 to 0.827) | 0.706 | 0.8 / 0.76 | fair |
| Pressure: Unchanged steps, share | 0.0879 (0.0673 to 0.115) | 0.0948 | 0.0593 / 0.0736 | fair |
| Pressure: Autocorrelation, 10 min | 0.667 (0.62 to 0.713) | 0.719 | 0.662 / 0.725 | fair |
| Links between signals: Air leak and pressure | -0.00374 (-0.0928 to 0.087) | -0.0718 | -0.0789 / -0.0975 | fair |
| Air-leak drop: Median 1 to 3 h after | 4.59 (2.97 to 6.05) | 7.77 | 4.47 / 4.5 | fair |

### Test on patients the generator did not see

The generator was rebuilt from three quarters of the real patients and compared with the remaining quarter, 12 times. The second row compares real patients with real patients, which is the best score possible. X-rays are left out because only 15 real patients have them.

| Held-out patients compared with | Close | Fair | Off | Mean KS distance |
|---|---:|---:|---:|---:|
| Synthetic patients | 73% | 22% | 5% | 0.230 |
| Other real patients | 77% | 19% | 4% | 0.213 |

### Main scale and shape checks

| Metric | Real (95% range) | Synthetic | In range |
|---|---:|---:|---:|
| Fluid per-patient mean | 274 (198 to 361) | 268 | yes |
| Fluid per-patient max | 503 (371 to 647) | 503 | yes |
| Fluid step SD | 2.63 (2.03 to 3.3) | 2.17 | yes |
| Fluid negative steps, share | 0.017 (0.0124 to 0.0222) | 0.0147 | yes |
| Fluid zero steps, share | 0.479 (0.424 to 0.541) | 0.494 | yes |
| Fluid readings in flat runs of 1 h or more, share | 0.327 (0.267 to 0.394) | 0.308 | yes |
| Fluid increment lag-1 autocorrelation | 0.617 (0.535 to 0.69) | 0.658 | yes |
| Patients starting fluid at 0, share | 0.671 (0.57 to 0.772) | 0.68 | yes |
| Air first reading | 148 (84.4 to 220) | 162 | yes |
| Air per-patient max | 466 (242 to 707) | 448 | yes |
| Air step SD | 31 (17.6 to 45.4) | 31.1 | yes |
| Air lag-1 autocorrelation | 0.591 (0.529 to 0.651) | 0.633 | yes |
| Patients with max air leak below 5, share | 0.127 (0.0633 to 0.215) | 0.14 | yes |
| Quiet-patient air readings above 50, share | 0.0218 (0.00747 to 0.0383) | 0.0215 | yes |
| Pressure per-patient min | 0.746 (0.657 to 0.832) | 0.706 | yes |
| Pressure per-patient mean | 1.17 (1.08 to 1.26) | 1.18 | yes |
| Pressure per-patient max | 1.95 (1.8 to 2.11) | 2.1 | yes |
| Pressure step SD | 0.136 (0.126 to 0.146) | 0.14 | yes |
| Pressure lag-1 autocorrelation | 0.667 (0.62 to 0.715) | 0.719 | **no** |
| Missing readings, share | 0.0226 (0.00192 to 0.0542) | 0.0105 | yes |
| Air per-patient max, median | 59.7 (37.8 to 94.2) | 94.3 | **no** |
| Air peak location, median fraction of trace | 0.11 (0.0525 to 0.24) | 0.125 | yes |
| Pressure readings above 4, share | 0.0175 (0 to 0.0417) | 0.00478 | yes |

- **Pooled KS distance to real (0 is identical):** `AirLeakFlow` 0.064, `LOWESSFluidOutput` 0.058, `MeasuredPleuralPressure` 0.069.
- **Pooled air-leak/fluid correlation:** real 0.714, synthetic 0.567.

### Removal time and overall similarity

| Stored `TOptimal` | Real | Synthetic |
|---|---:|---:|
| stored values present | 78 of 78 | 100 of 100 |
| exactly 24 h, share | 0.615 | 0.640 |
| 24 h or less, share | 0.718 | 0.740 |
| quantiles 10/25/50/75/90% | 23.7 / 24.0 / 24.0 / 37.5 / 75.7 | 23.9 / 24.0 / 24.0 / 34.2 / 65.5 |

- **Never meet the full rule inside the recording:** real 13.9%, synthetic 13.0%.
- **Rule recomputed from the signals agrees with the stored label:** real 48 of 69 (average over 20 sets of random weights; agreement ranges from 46 to 50), synthetic 87 of 87.
- **Spearman, first-16-hour mean air leak vs `TOptimal`:** real 0.566 (n=78), synthetic 0.557 (n=100).
- **AUC for `TOptimal` > 24 h from the first 16 hours:** train synthetic, test real 0.679 (0.535 to 0.810); real only, 5-fold 0.804 (0.677 to 0.911).
- **Telling real from synthetic (0.5 is indistinguishable):** whole patients 0.912, whole patients without X-ray counts 0.520, six-hour windows 0.336. Strongest patient-level drivers: `CXR events`, `AirLeakFlow.min`, `AirLeakFlow.median`.
- **Nearest real patient:** median distance 0.140 for synthetic patients against 0.110 between real patients; 5% of synthetic patients are closer than the real 5th percentile. Exact copies of a real trace: 0.
<!-- results:end -->

## Limitations

- **Tuned on all 79 patients.** The held-out test rebuilds the generator without some patients, but its fixed settings were chosen using all of them, so it is only a partly independent check.
- **Results vary by seed.** Across eight seeds, 69 to 76 of the 85 statistics were close and 0 to 3 were off. The most common misses were the longest flat fluid run and how fluid changes relate an hour apart.
- **Label tests are partly circular.** Air leak is built to meet the criterion at a real patient's resolution time, so a model trained on this data and tested on the real patients scores above 0.5 partly by construction. That score averages 0.72 over eight seeds (0.65 to 0.84), below the 0.80 from training on real patients.
- **X-ray coverage differs.** Only 15 of the 79 real patients have CXR rows, while every synthetic patient does. CXR counts per patient are therefore not comparable, and this is the main thing that separates real from synthetic patients. Without X-ray counts, a classifier does barely better than guessing.
- **Real labels do not always follow the rule.** Some real `TOptimal` values differ from what the rule gives on the same patient's signals. The synthetic labels always agree with it, so they are cleaner than the real ones.
- **Two kinds of real label were made consistent.** One long-stay real patient is labeled 24 hours although the leak never resolved, and one resolved only after 47 hours. Synthetic patients based on them resolve by hour 24.
- **Air leak and fluid are linked more weakly than in the real data.** See the pooled correlation above. It rests on a few very long stays and moves a lot between seeds.
- **High-output patients are slightly under-represented,** because draws that break the fluid criterion at the labeled time are redrawn.
- **Weights are invented.** Real patients' weights are unknown, so nothing shows how well these match.
- Synthetic dates are arbitrary and fall in 2026.

## What the paper says about open questions

| Question | Answer in the paper |
|---|---|
| How is `TOptimal` defined? | Section 3.2: removal labels are "adjusted to reflect the optimal time", using the criteria above. Times are counted in hours after surgery. It does not explain the 24-hour minimum or labels later than the recording. |
| Why do only 15 of 79 patients have X-rays? | Not answered. It says all patients have a film on day 1 and later ones on demand, so the missing rows are treated as missing data, and every synthetic patient gets films. |
| Is body weight available? | The fluid rule needs it, but the paper gives no weights. This project uses estimated weights, explained above. |

## Reference

W. Klement et al., "The validation of chest tube management after lung resection surgery using a random forest classifier," *International Journal of Data Science and Analytics* 13 (2022), 251-263. [doi:10.1007/s41060-021-00296-8](https://doi.org/10.1007/s41060-021-00296-8)
