# EEG-Based Cognitive State Analysis and Adaptive Learning Model

[![tests](https://github.com/fatmabeyzatt/bbbd-eeg-adaptive-learning/actions/workflows/tests.yml/badge.svg)](https://github.com/fatmabeyzatt/bbbd-eeg-adaptive-learning/actions/workflows/tests.yml)

**Türkçe sürüm:** [README.md](README.md)

![Window-by-window playback of one recording in the offline replay interface](docs/images/replay_demo.gif)

*Offline replay of precomputed outer-test predictions; this is not live EEG. The interface text is in Turkish.*

**Online demo:** DEMO_URL — runs on a sample subset; see [Online demo](#online-demo).

> **Status:** Research prototype, phase 1 complete. For BBBD Experiments 2 and 3 the
> project implements and tests data validation, quality control, windowing, feature
> extraction, nested leave-one-participant-out evaluation over 58 participants,
> probability calibration, soft voting, paired bootstrap comparisons, a temporal
> attention-state layer and an offline replay interface (477 tests). The system does
> not acquire live EEG, does not make clinical assessments and does not infer a
> "learning style".

## Highlights

- **Leakage-safe evaluation:** model selection, scaling, calibration and ensemble
  weights are fitted on training participants only, using a 58-fold
  leave-one-participant-out (LOSO) outer loop and a participant-grouped inner loop.
- **Honest results:** on unseen participants, window-level balanced accuracy is about
  **0.59** and recording-level balanced accuracy about **0.63**: above chance (0.50)
  but moderate. Neither soft voting nor the temporal layer showed a statistically
  supported advantage.
- **Reproducible pipeline:** deterministic, resumable long-running jobs with source
  hashes, run signatures, atomic checkpoints and completion markers.
- **Offline Attention Replay:** a local Streamlit interface that replays verified
  outer-test predictions in time order and hides ground truth by default.

## Summary

This TEKNOFEST research project studies a participant's current attention tendency
from recorded EEG signals in the BBBD dataset and aims to suggest rule-based content
presentation strategies from that tendency. The system does not produce a "learning
style", does not make clinical assessments and does not claim to receive live data
from an EEG device.

## Research question

To what extent can theta, alpha and beta band features extracted from BBBD
Experiment 2 and 3 recordings distinguish the `ses-01` (attentive) and `ses-02`
(distracted_dual_task) experimental conditions in a previously unseen participant
without data leakage, and how can calibrated model uncertainty and temporal trends be
used in a safe decision-support layer?

"distracted_dual_task" is the name of an experimental condition; it is not an
independent, definitive label of "high cognitive load".

## Data

The source is **The Brain, Body, and Behavior Dataset (BBBD): Multimodal Recordings
during Educational Videos** (Madsen, Kuppa and Parra). It is downloaded from Zenodo:
<https://zenodo.org/records/19241964>
(DOI: [10.5281/zenodo.19241964](https://doi.org/10.5281/zenodo.19241964)).
The Zenodo page lists the data license as **Creative Commons Attribution 4.0
International (CC BY 4.0)**. Follow the license and citation information on the
Zenodo page, and cite the dataset and the related paper
(Madsen, J., Kuppa, N. & Parra, L. C., bioRxiv 2025,
doi: [10.1101/2025.04.29.651259](https://doi.org/10.1101/2025.04.29.651259)).
A newer version of the Zenodo record may exist; check the version on the page.

- Download `experiment2.zip` and `experiment3.zip` into `data/raw/`;
  `scripts/00_extract_archives.py` extracts them safely.
- **Raw data, derived features and result files are not part of this repository**
  (`.gitignore` excludes the contents of `data/` and `outputs/`).
- Raw files are treated as read-only and never modified; derived data are written to
  separate folders.

Only Experiments 2 and 3 are used: both contain EEG and provide the `ses-01`/`ses-02`
session structure needed for the attention comparison. Experiment 1 has no EEG;
Experiments 4 and 5 do not provide a suitable label structure for this binary task.
The analysis uses 58 participants (Experiment 2: 30, Experiment 3: 28), 588
recordings and 40,576 windows per class.

## Method as implemented

1. Archive validation, safe extraction and a paired raw/processed EEG recording
   manifest.
2. Header quality control with MNE; `biosemi64` channel mapping, 5 regions (frontal,
   central, temporal, parietal, occipital) and common average reference (CAR). No
   additional filter is applied to the processed BDF files.
3. Segmentation of the 128 Hz signal into 4-second windows with a 2-second stride;
   paired, overlap-safe exclusion of local near-zero artefacts in the processed
   signal.
4. Regional theta (4–8 Hz), alpha (8–13 Hz) and beta (13–30 Hz) absolute/relative
   power, ratio and spectral entropy features from SciPy Welch PSD (65 features).
5. Paired participant-level exploratory analysis (Wilcoxon, effect sizes, FDR).
6. Nested LOSO for Logistic Regression, Linear SVM and Random Forest: 58 outer folds,
   hyperparameter selection by five-fold participant-group CV on the remaining 57
   participants.
7. Probability calibration (sigmoid/isotonic, selected by participant-macro Brier)
   learned only from group-disjoint out-of-fold scores.
8. Soft voting over calibrated probabilities with weights selected in the inner loop,
   compared by participant-paired bootstrap.
9. Uncertainty (entropy, margin) and model-disagreement audit for calibrated LR.
10. A temporal attention-state layer on calibrated LR probabilities (exponential
    smoothing, threshold, consecutive-window rule), compared with a simple persistence
    baseline by paired bootstrap.
11. An offline replay core for verified outer-test predictions, a Streamlit interface
    and demo scenarios that are not selected by performance.

**Not done / future work:** nested, leakage-safe **stacking was not implemented**.
RBF-SVM was only tried in a small scalability check and was not part of the main
comparison. An Experiment 2→3 / 3→2 domain transfer test and a `none` reference
sensitivity analysis were planned but are not reported as results. Decision-support
thresholds are not scientifically validated. Instead of streaming raw EEG at 128
samples/s, the project replays precomputed predictions.

## Participant-wise evaluation

Overlapping EEG windows from the same participant are strongly similar. A random
window split puts the same person in both training and test sets and produces
optimistic results. The primary evaluation is therefore 58-fold LOSO, with
participant-grouped GroupKFold for inner model selection. The test fold is never used
for scaling, feature selection, calibration, ensemble weights, temporal thresholds or
hyperparameter selection. The primary metric is participant-macro balanced accuracy:
the mean of 58 per-participant balanced accuracy values.

## Results

All numbers come from the outer-test predictions of 58 participants (unseen
participants). Sources: `outputs/metrics/full_loso_summary.json`,
`full_calibration_summary.json`, `full_soft_voting_summary.json`,
`full_temporal_summary.json` and the bootstrap summaries. These files are not in the
repository; they are produced by running the pipeline.

### Single models and soft voting

| Model | Window BA (participant mean) | ROC AUC (participant mean) | Recording BA* | Brier (calibrated) | ECE (calibrated) |
|---|---|---|---|---|---|
| Logistic Regression | 0.587 (95% CI 0.567–0.607) | 0.657 | 0.631 | 0.242 | 0.107 |
| Linear SVM | 0.585 (95% CI 0.565–0.604) | 0.652 | 0.631 | 0.242 | 0.103 |
| Random Forest | 0.570 (95% CI 0.552–0.588) | 0.612 | 0.612 | 0.244 | 0.080 |
| Selected soft voting | 0.586 (95% CI 0.566–0.607) | 0.647 | 0.639 | 0.242 | 0.102 |

\* For the single models, recording-level BA from uncalibrated nested LOSO, pooled
over all 588 recordings; for soft voting, participant-mean recording-level BA.
Window BA and ROC AUC for the single models come from uncalibrated nested LOSO;
calibration did not materially change discrimination (e.g. LR 0.587 → 0.588).

- The pre-specified Brier difference between soft voting and calibrated LR is
  `-0.00009`, 95% bootstrap CI `[-0.00088, 0.00076]`: **inconclusive**, no reliable
  advantage. Calibrated **Logistic Regression** was therefore fixed as the primary
  model because it is simple and interpretable (this is not a claim of statistical
  superiority).
- Calibration reduced ECE from 0.122 to 0.107 for LR and from 0.101 to 0.080 for RF.

![Participant-mean balanced accuracy with 95% confidence intervals for each model; all slightly above chance](docs/images/model_comparison.png)

![Balanced accuracy of the 58 participants for Logistic Regression; 10 participants are below chance](docs/images/participant_distribution.png)

### Temporal layer (participant-mean recording-level BA)

| Method | Recording BA | Attentive false-alert rate | Distracted miss rate |
|---|---|---|---|
| Instantaneous LR (every window) | 0.510 | 0.952 | 0.028 |
| Simple persistence baseline | 0.597 | 0.555 | 0.252 |
| Inner-selected temporal rule | 0.627 | 0.281 | 0.466 |

- Selected temporal rule minus persistence: `+0.030`, 95% CI `[-0.015, 0.077]`:
  **inconclusive**. The temporal rule reduces false alerts but increases misses and
  first-alert latency (about 48 s → 72 s). This is a safety/sensitivity trade-off,
  not a net improvement.

![Temporal layer: recording-level balanced accuracy and false-alert and miss rates](docs/images/temporal_comparison.png)

The figures (with Turkish labels) can be regenerated from `outputs/metrics/` with
`scripts/21_make_readme_figures.py`.

### Interpretation and limitations

- A window-level BA of ~0.59 is a modest separation, close to chance (0.50).
  Variation across participants is large (about 0.43–0.74 for LR), and the model is
  below chance for some participants.
- The higher recording-level values come from aggregating windows; there are few
  recordings per participant and the values vary strongly between people.
- BBBD labels are constant within each recording, so the temporal layer cannot show
  that it detects real within-recording attention transitions.
- The results are limited to laboratory conditions, two experiments and 58
  participants.

## Roadmap

**Phase 1: Signal analysis and attention-tendency prediction (complete)**

- Data validation, quality control, windowing and regional band-power features
- Classification with leakage-safe nested LOSO (LR, Linear SVM, Random Forest)
- Probability calibration, soft voting and paired bootstrap comparisons
- Uncertainty and model-disagreement audit, temporal attention-state layer
- Offline replay interface for verified predictions

**Phase 2: Adaptive learning module (in development)**

- A module that adapts how educational text is presented according to the attention
  tendency estimated from EEG (for example splitting text into sections, or
  suggesting a summary or a review)
- A component that shows the user a recommended focus duration
- The replay interface currently contains only a fixed, rule-based, non-diagnostic
  suggestion text. `src/bbbd_eeg/decision_support.py` is a reserved skeleton for this
  module and is not implemented yet.

Phase 2 has not been scientifically validated. The effect of text adaptation or a
recommended focus duration on learning has not been tested in this project, so Phase
2 outputs will not be presented as a proven educational intervention. Because BBBD
labels are constant within each recording, validating time-dependent suggestions such
as focus duration needs separate data and a separate study design.

**Other possible work:** nested, leakage-safe stacking; a deep learning comparison
(e.g. EEGNet) under the same LOSO protocol; participant-specific calibration; an
Experiment 2↔3 transfer test; and processing raw EEG as a 128 samples/s stream.

## Pipeline / scripts

Scripts in `scripts/` are run in numeric order. Long jobs usually offer `--plan` /
validation modes and explicit confirmation flags; see each script's `--help`.

| Script | Description |
|---|---|
| `00_extract_archives.py` | Safely and repeatably extracts validated BBBD ZIP archives. |
| `01_inspect_dataset.py` | Inspects ZIP archives and extracted folders and builds an inventory. |
| `01_build_eeg_manifest.py` | Builds a paired recording manifest from Experiment 2/3 BDF files. |
| `02_inspect_channel_metadata.py` | Inspects channel, electrode and BIDS EEG sidecar metadata. |
| `02_quality_control.py` | Runs MNE header quality control on eligible recordings. |
| `03_validate_windowing.py` | Validates 4 s / 2 s windowing. |
| `03_extract_features.py` | Extracts Welch-based regional band-power features (pilot and full extraction). |
| `03_diagnose_invalid_windows.py` | Diagnoses low-power (near-zero) windows. |
| `03_build_window_exclusions.py` | Builds the paired, overlap-safe window exclusion manifest. |
| `04_run_eda.py` | Runs the paired participant-level exploratory analysis. |
| `05_build_evaluation_protocol.py` | Builds LOSO/GroupKFold fold manifests without training models. |
| `06_run_model_pilot.py` | Two-outer-fold baseline model engineering pilot. |
| `07_run_nested_benchmark.py` | Two-fold nested search and RBF scalability benchmark. |
| `08_run_full_loso.py` | Resumable 58-fold nested LOSO evaluation. |
| `09_run_calibration_pilot.py` | Two-fold calibration pilot. |
| `10_run_full_calibration.py` | 58-fold group-disjoint probability calibration. |
| `11_run_soft_voting_pilot.py` | Two-fold soft-voting pilot. |
| `12_run_full_soft_voting.py` | 58-fold soft-voting evaluation. |
| `13_run_soft_voting_bootstrap.py` | Participant-paired bootstrap comparison for soft voting. |
| `14_run_uncertainty_audit.py` | Calibrated-LR uncertainty and model-disagreement audit. |
| `15_run_temporal_pilot.py` | Two-fold temporal attention-state pilot. |
| `16_run_full_temporal.py` | 58-fold temporal evaluation. |
| `17_run_temporal_bootstrap.py` | Participant-paired bootstrap for the temporal layer. |
| `18_run_offline_replay_pilot.py` | Read-only offline replay pilot. |
| `19_run_offline_replay_ui.py` | Validates or launches the local Streamlit replay UI. |
| `20_prepare_replay_demo_scenarios.py` | Prepares or verifies deterministic demo scenarios. |
| `21_make_readme_figures.py` | Builds the README figures in `docs/images/` from the metric files. |
| `22_build_demo_bundle.py` | Builds or verifies the small verified replay subset (`demo_data/`) for the online demo. |

Some numbers are shared by several scripts and some numbers are skipped. Scripts were
not renamed, so that references in earlier commits and documents stay valid. Four
placeholder scripts from the initial skeleton, which only raised
`NotImplementedError`, were removed:

- `04_train_base_models.py`, `06_evaluate_models.py`: baseline training and evaluation
  are done by `06_run_model_pilot.py`, `07_run_nested_benchmark.py`,
  `08_run_full_loso.py` and `10_run_full_calibration.py`.
- `05_train_ensemble.py`: soft voting is done by `11_run_soft_voting_pilot.py` and
  `12_run_full_soft_voting.py`. Stacking was not implemented (future work).
- `07_run_realtime_simulation.py`: replay of precomputed predictions is done by
  `18_run_offline_replay_pilot.py` and `19_run_offline_replay_ui.py`. Streaming raw EEG
  at 128 samples/s was not implemented (future work).

## Offline Attention Replay interface

The Streamlit interface replays precomputed, verified outer-test predictions in time
order. It is not live EEG: it does not read raw EEG, make new predictions or fit
models. Analysis mode is off by default. When enabled, the ground truth it can show is
not a model input and does not change the replay order or the temporal state. Because
BBBD labels are constant within a recording, the temporal states do not validate real
within-recording attention transitions. The learning suggestion is prototype
presentation behaviour, not a scientifically validated intervention.

!["Sustained attention decrease" demo scenario: the temporal alarm is active and the prototype suggestion is shown](docs/images/ui_sustained.png)

!["Model disagreement" demo scenario: the LR, SVM and RF votes differ](docs/images/ui_disagreement.png)

*The screenshots show an offline replay of precomputed predictions; this is not live
EEG. Analysis mode is off and no ground-truth label is shown.*

Headless source and view check:

```powershell
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py --check
```

Read-only verification of the deterministic demo scenario manifest:

```powershell
.\.venv\Scripts\python.exe scripts\20_prepare_replay_demo_scenarios.py --verify
```

Launch on localhost only:

```powershell
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py
```

The interface uses `http://127.0.0.1:8501` by default; stop it with `Ctrl+C` in the
terminal. The `Demo senaryosu` (demo scenario) menu in the sidebar offers
presentation shortcuts found in canonical order and not selected by performance.
`Serbest kayıt seçimi` (free recording selection) returns to normal participant and
recording selection. The prediction-limitation scenario is visible only in analysis
mode and is cleared safely when analysis mode is switched off. Public scenarios are
selected without labels, and the default view contains no ground truth. The interface
text is in Turkish.

These scenarios are not a scientific sample, evidence of model performance or
validation of live EEG. Canonical-first selection does not change the model,
threshold, guidance rule or replay order.

The full interface needs the `outputs/` files produced by the pipeline, which are not in
the repository. Without them the interface opens on the verified sample subset in
`demo_data/` (see "Online demo" below).

## Online demo

**Demo link:** DEMO_URL *(to be added after deploying to Streamlit Community Cloud)*

The full pipeline outputs (~120 MB of prediction files) are not in the repository, so
the online demo runs on a small, verified subset in `demo_data/`. When the full outputs
are missing the app switches to this bundle automatically and shows a banner (in
Turkish) saying it is an online demo on a sample subset, an offline replay of
precomputed predictions and not live EEG.

- **Contents:** 4 participants (`exp2_sub-01`, `exp2_sub-02`, `exp3_sub-01`,
  `exp3_sub-02`), 40 recordings, 5,538 windows; `replay_subset.csv` is about 1.9 MB. No
  raw EEG, only the prediction, uncertainty and temporal-state fields the UI uses.
- **Selection rule:** the first two participants of each experiment in outer-fold order,
  plus the participant used by the demo scenarios. Selection does not look at
  performance, probabilities or labels; the subset is not a scientific sample.
- **Privacy:** recordings are stored only under opaque `replay-recording-…` IDs; the
  canonical recording names, which carry the session (condition), are not in the
  bundle. The true label is shown only when "Analysis mode" is switched on explicitly.
- **Provenance:** `demo_data/manifest.json` binds the bundle to the SHA-256 of every full
  source file, the offline replay run signature and the table's own SHA-256. The app
  verifies the bundle on every start and refuses an altered one. The bundle is built
  from the full outputs with `scripts/22_build_demo_bundle.py --build`; `--verify`
  checks it without the full outputs and `--verify-sources` rebuilds it byte for byte
  from them.
- **Data attribution:** BBBD dataset (Madsen, Kuppa and Parra; Zenodo 19241964), used
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The data source can be chosen with an environment variable: `BBBD_REPLAY_DATA=auto`
(default), `full` or `demo`. To try demo mode locally:

```powershell
$env:BBBD_REPLAY_DATA = "demo"; .\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

### Deploying to Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose
   **Create app → Deploy a public app from GitHub**.
2. Repository: `fatmabeyzatt/bbbd-eeg-adaptive-learning`, Branch: `main`,
   Main file path: `app/streamlit_app.py`.
3. Under **Advanced settings** pick Python **3.13** (same as CI). Dependencies are
   installed from `app/requirements.txt`, pinned to the same versions as
   `requirements-lock.txt`. No secrets are needed.
4. Click **Deploy** and put the resulting address in place of DEMO_URL above.


## Scientific limitations

- The output is limited to distinguishing experimental conditions and the current
  attention tendency.
- No "learning style" or clinical diagnosis is produced.
- `ses-02` is not treated as definitive evidence of high cognitive load.
- The dataset, laboratory conditions and participant sample limit generalisability.
- Decision-support thresholds are not scientifically validated.
- Real hardware latency and online artefact behaviour are not validated by this
  simulation.

## Project structure

```text
bbbd-eeg-adaptive-learning/
├── app/              # Streamlit replay interface (Cloud entrypoint: streamlit_app.py)
├── configs/          # default.yaml, channel regions, replay settings
├── data/             # raw/processed/features (not in the repository, .gitignore)
├── demo_data/        # small verified replay subset for the online demo
├── docs/             # methodology, decisions, scope, lessons learned (Turkish)
├── notebooks/
├── outputs/          # metrics, predictions, figures (not in the repository)
├── scripts/          # numbered pipeline scripts 00–22
├── src/bbbd_eeg/     # package: QC, windowing, features, evaluation, replay
└── tests/            # pytest tests
```

## Windows PowerShell development setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py --check
.\.venv\Scripts\python.exe scripts\19_run_offline_replay_ui.py
```

**Tests and CI:** GitHub Actions (`.github/workflows/tests.yml`) runs the tests on
Windows with Python 3.13 on every push. The BBBD data and pipeline outputs are not
available in CI, so the 17 integration tests that read them are marked with
`requires_outputs` and skipped with an explicit reason; CI runs the tests that need
no data. The full suite (477 tests) runs locally with the data and pipeline outputs.

`requirements-lock.txt` pins the package versions the results were produced with and
installs the project in editable (`-e .`) mode; CI uses the same file.
`requirements.txt` is only a loose list of direct dependencies. Newer scikit-learn
releases (1.10+) are not compatible with the current code.

Machine-specific paths go into `configs/local.yaml`, using
`configs/local.example.yaml` as a template (this file is not committed). Setting up
the environment does not start EEG analysis or model training. See the `docs/` folder
(in Turkish) for details: [methodology](docs/methodology.md),
[decisions](docs/decisions.md), [scope](docs/project_scope.md),
[dataset plan](docs/dataset_plan.md).

## Lessons learned

What I learned about EEG, data leakage, evaluation and engineering in this project is
collected (in Turkish) in [docs/ogrendiklerim.md](docs/ogrendiklerim.md).

## License

The source code is released under the [MIT license](LICENSE). The BBBD dataset is not
included in this repository and is subject to its own license (CC BY 4.0 according to
the Zenodo page); follow the dataset's license and citation terms when using the data.
