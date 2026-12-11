# ICU Antibiotic Overuse Detection (MIMIC-IV)

Members : ANU GOPAL V - 253215,
          ABHI P VIJAY - 253225

An exploratory, reproducible analysis of ICU antibiotic prescribing patterns using MIMIC-IV v3.1. The project builds antibiotic courses, applies three rule-based indicators, trains a Day-1 logistic-regression model for the Rule 2 label, and presents aggregate results in a Streamlit dashboard.

> **Interpretation:** These rules identify documentation and timing patterns; they do not establish that an antibiotic was clinically unnecessary. Prescription records represent orders, not administrations. This project is for research and education, not clinical decision-making.

## Dashboard

The repository contains a Streamlit app at [`dashboard/app.py`](dashboard/app.py). It reads the aggregate-only file [`outputs/dashboard_summary.json`](outputs/dashboard_summary.json), and does not load or display patient-level data.

**Live dashboard:** [Open the Streamlit Community Cloud app](https://antibiotic-overuse-icu-mimic4-hhf8lbcnku6fvl3bj3uuux.streamlit.app/). The deployment is connected to `anugopalv/antibiotic-overuse-icu-mimic4` on the `main` branch, using `dashboard/app.py`.

**Dashboard screenshots:** No screenshots are currently included in the repository. To add one, capture the running dashboard and commit an image such as `docs/images/dashboard-overview.png`, then embed it here:

```markdown
![Dashboard overview](docs/images/dashboard-overview.png)
```

Avoid including patient-level data or identifiers in screenshots. The app is designed to show aggregate results only.

## What is included

- `scripts/build_courses.py` — identifies systemic antibiotic orders during ICU stays, groups orders into courses, and derives rule fields.
- `scripts/build_features.py` — creates the Day-1 course feature table and Rule 2 label.
- `scripts/train_day1_model.py` — trains patient-grouped logistic-regression models and reports aggregate metrics.
- `scripts/robustness_day1.py`, `scripts/explain_day1.py` — robustness and explanation analyses.
- `scripts/export_dashboard_summary.py` — exports aggregate rules and model results to JSON and checks that patient-level identifier field names are absent.
- `dashboard/app.py` — five-tab Streamlit dashboard: Overview, Rules, Day-1 model, Explanations, and Cost and caveats.
- `config.py` — local MIMIC-IV data directory and expected input filenames.

## Current results

The following are the values recorded in the checked-in dashboard summary; they are reported here as project outputs, not as clinical conclusions.

| Measure | Summary value |
|---|---:|
| ICU antibiotic courses | 149,335 |
| Patients / admissions | 44,006 / 54,372 |
| Rule 1: patients with no microbiology rows during admission | 6,272 / 44,006 (14.3%) |
| Rule 2: courses with no culture in the 24 hours before antibiotic start (all courses) | 58,598 / 149,335 (39.2%) |
| Rule 2 strict subset: same pattern among admissions with at least one culture | 48,986 / 139,723 (35.1%) |
| Rule 3: negative-culture courses continued beyond 72 hours | 33,917 / 149,335 (22.7% of all courses; 32.8% of valid negative-culture courses) |
| Day-1 model test-set AUROC / AUPRC / Brier score | 0.707 / 0.559 / 0.199 |
| Precision among the top 20% of predicted-risk courses | 0.595 |

Rule 3 is marked **preliminary** in the project summary; the 72-hour start point and possible surveillance cultures require review. The model predicts the Rule 2 documentation/timing label, not clinical appropriateness. The cost figures shown by the dashboard are hypothetical sensitivity scenarios based on an assumed 2.5 extra days per course, not measured costs or guaranteed savings.

## Data and privacy

This project expects the following MIMIC-IV files under `data/raw/` (configured in [`config.py`](config.py)):

- `prescriptions.csv.gz`
- `microbiologyevents.csv.gz`
- `admissions.csv.gz`
- `icustays.csv.gz`

MIMIC-IV is a credentialed-access dataset. Obtain access through its official process and follow its data-use requirements; the dataset is not included here. Do not commit source data or patient-level derived files. The repository's `.gitignore` excludes `data/` and common patient-level output formats. The dashboard summary is intended to contain aggregate values only.

## Setup

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install the packages used by the dashboard and analysis scripts:

```bash
python -m pip install --upgrade pip
python -m pip install streamlit pandas duckdb numpy scikit-learn joblib shap pyarrow matplotlib
```

The checked-in `requirements.txt` currently lists only `streamlit` and `pandas`, which are sufficient for the dashboard app itself but not the full analysis pipeline.

## Run the dashboard

The checked-in aggregate summary lets you run the dashboard without downloading MIMIC-IV or running the pipeline:

```bash
streamlit run dashboard/app.py
```

The dashboard expects `outputs/dashboard_summary.json` to exist. If it is missing, the app displays an error explaining that the summary export must be run first.

## Rebuild the analysis

1. Place the four authorized MIMIC-IV v3.1 files listed above in `data/raw/`.
2. If your files are elsewhere, update `DATA_DIR` in `config.py`.
3. Run the course and feature builders:

   ```bash
   python scripts/build_courses.py
   python scripts/build_features.py
   ```

4. Train the Day-1 model and generate the supporting outputs required by the summary exporter:

   ```bash
   python scripts/train_day1_model.py
   python scripts/robustness_day1.py
   python scripts/explain_day1.py
   ```

5. Export the aggregate dashboard summary and launch the dashboard:

   ```bash
   python scripts/export_dashboard_summary.py
   streamlit run dashboard/app.py
   ```

Intermediate patient-level tables and fitted model files are written beneath `data/processed/` and are excluded from Git. Run the pipeline only in an environment authorized to access the dataset.

## Definitions and limitations

- **Rule 1:** An antibiotic-treated patient has no microbiology rows during the admission (patient-level).
- **Rule 2:** No culture was collected in the 24 hours before an antibiotic course starts (course-level). This is the label used for the Day-1 model.
- **Rule 3 (preliminary):** A negative-culture course continues for more than 72 hours after culture collection. It uses collection time, not report time, and may include surveillance cultures.
- Courses are derived from prescription orders; recorded durations are order-based.
- The model uses clinical and workflow features available around Day 1. It excludes age, vital signs, and severity scores; demographic variables are excluded from the primary model.
- The dashboard's cost scenarios assume 2.5 extra days per Rule 2 course and two illustrative ICU-day costs. They are sensitivity calculations, not measured savings.
- This is a retrospective analysis of MIMIC-IV and does not establish causal effects or prospective performance.

## License and citation

No license or dataset citation instructions are currently specified in this repository. Before redistributing or publishing derived materials, add the appropriate project license and cite MIMIC-IV according to its official guidance.



