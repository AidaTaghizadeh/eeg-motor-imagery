# EEG Motor Imagery Classification (PhysioNet EEGBCI)

A clean, reproducible starter project for **EEG Motor Movement/Imagery** using the
PhysioNet **EEGBCI** dataset (a.k.a. EEG Motor Movement/Imagery). It includes
scripts to download data with `mne`, preprocessing utilities, a baseline feature
pipeline, and a simple classifier with subject-wise cross‑validation.

> ✅ Focus task in this starter: **Left vs Right hand motor imagery** (runs 3/7/11 vs 4/8/12).
You can extend to other runs (both fists/feet) or to multi-class.

---

## Quickstart

### 1) Setup
```bash
# clone your repo (after you upload this template)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Download EEGBCI data (PhysioNet)
This uses MNE's official helper for the EEGBCI dataset and stores EDF files under `data/raw/eegbci/`.

```bash
python scripts/download_eegbci.py --subjects 1 2 --runs 3 4 7 8 11 12
```

- **Subjects**: integers 1–109.
- **Runs** (defaults to left/right imagery sets): 3,4,7,8,11,12.

> Note: Downloading from PhysioNet may prompt for access via MNE's downloader.
Files are cached locally; reruns are fast.

### 3) Train baseline (subject‑wise CV)
```bash
python -m src.eegmi.train --data_root data/raw/eegbci --subjects 1 2 --window 2.0 --step 1.0
```
This will:
- Load each subject's left/right runs
- Band‑pass (7–30 Hz), resample to 128 Hz, average reference
- Create sliding windows (2 s by default) labeled by run class
- Extract simple bandpower + entropy + Hjorth features per channel
- Evaluate a balanced Logistic Regression with **GroupKFold** (group=subject)

Outputs: macro‑F1, confusion matrix; saves a report to `reports/metrics.txt`.

---

## Project Structure
```
eeg-motor-imagery-starter/
├─ README.md
├─ LICENSE
├─ requirements.txt
├─ .gitignore
├─ configs/
│  └─ default.yaml
├─ scripts/
│  └─ download_eegbci.py
├─ src/
│  └─ eegmi/
│     ├─ __init__.py
│     ├─ paths.py
│     ├─ preprocess.py
│     ├─ features.py
│     └─ train.py
├─ data/
│  ├─ raw/          # EDF files land here (ignored by git)
│  ├─ interim/      # intermediate (ignored)
│  ├─ processed/    # features, etc. (ignored)
│  └─ sample/       # tiny placeholders kept in git
├─ models/          # saved models (ignored)
├─ reports/         # metrics, figures (ignored)
├─ notebooks/       # optional exploration
└─ tests/
   └─ test_imports.py
```

---

## Tasks & Extensions
- Replace sliding‑window labels with event‑based epochs from run annotations.
- Add **CSP + LDA** pipeline (classic BCI).
- Try deep learning (1D‑CNN) on raw windows.
- Multi‑class (left/right/both‑fists/both‑feet) and **subject transfer** experiments.

---

## Data & Acknowledgments
- Dataset: *EEG Motor Movement/Imagery (EEGBCI)* on PhysioNet.
- Loader: `mne.datasets.eegbci` helpers.
- Please respect the dataset’s license and citation requirements.

---

## License
This template is released under the MIT License (see `LICENSE`). Cite PhysioNet/MNE per their terms.
