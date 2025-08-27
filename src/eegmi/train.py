import argparse, re
from pathlib import Path
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump

from .preprocess import load_raw_edf
from .features import extract_window_features
from .paths import REPORTS, MODELS

# EEGBCI raw file pattern example: S001R03.edf
LEFT_RUNS  = {3,7,11}   # default left‑hand imagery runs
RIGHT_RUNS = {4,8,12}   # default right‑hand imagery runs

def run_id_from_fname(fname: str):
    m = re.search(r'R(\d{2})', Path(fname).name.upper())
    return int(m.group(1)) if m else None

def subject_id_from_fname(fname: str):
    m = re.search(r'S(\d{3})', Path(fname).name.upper())
    return int(m.group(1)) if m else None

def collect_files(data_root: Path, subjects, runs=None):
    files = []
    for s in subjects:
        subj = f"S{s:03d}"
        for f in sorted((data_root).rglob(f"{subj}R*.edf")):
            r = run_id_from_fname(str(f))
            if runs and r not in runs:
                continue
            files.append(str(f))
    return files

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="data/raw/eegbci", help="folder with EDF files")
    ap.add_argument("--subjects", type=int, nargs="+", required=True, help="subject IDs, e.g. 1 2 3")
    ap.add_argument("--window", type=float, default=2.0, help="window length (s)")
    ap.add_argument("--step", type=float, default=1.0, help="step between windows (s)")
    ap.add_argument("--l_freq", type=float, default=7.0)
    ap.add_argument("--h_freq", type=float, default=30.0)
    ap.add_argument("--resample", type=int, default=128)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    # collect only left/right runs by default
    wanted_runs = LEFT_RUNS.union(RIGHT_RUNS)

    allX, ally, groups = [], [], []
    print("Scanning EDF files...")
    files = collect_files(data_root, args.subjects, runs=wanted_runs)
    if not files:
        print("No EDF files found. Did you run scripts/download_eegbci.py ?")
        return

    for f in tqdm(files):
        r = run_id_from_fname(f)
        s = subject_id_from_fname(f)
        label = 0 if r in LEFT_RUNS else 1  # 0=left, 1=right

        raw = load_raw_edf(f, l_freq=args.l_freq, h_freq=args.h_freq, resample=args.resample)
        X, names, idx = extract_window_features(raw, window_sec=args.window, step_sec=args.step)
        y = np.full((X.shape[0],), label, dtype=int)

        allX.append(X)
        ally.append(y)
        groups.append(np.full((X.shape[0],), s, dtype=int))

    X = np.vstack(allX)
    y = np.concatenate(ally)
    groups = np.concatenate(groups)

    print(f"Total windows: {X.shape[0]} | Features per window: {X.shape[1]} | Subjects: {np.unique(groups).size}")

    clf = make_pipeline(
        StandardScaler(with_mean=False),  # sparse‑friendly; safe for many features
        LogisticRegression(max_iter=2000, class_weight='balanced', n_jobs=None)
    )

    gkf = GroupKFold(n_splits=min(5, np.unique(groups).size))
    y_true, y_pred = [], []
    for tr, te in gkf.split(X, y, groups):
        clf.fit(X[tr], y[tr])
        y_pred.append(clf.predict(X[te]))
        y_true.append(y[te])
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    report = classification_report(y_true, y_pred, target_names=["left","right"], digits=3)
    cm = confusion_matrix(y_true, y_pred)
    print(report)
    print(cm)

    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(REPORTS / "metrics.txt", "w") as f:
        f.write(report + "\n")
        f.write(np.array2string(cm))

    MODELS.mkdir(parents=True, exist_ok=True)
    dump(clf, MODELS / "baseline_lr.joblib")
    print(f"Saved report to {REPORTS / 'metrics.txt'} and model to {MODELS / 'baseline_lr.joblib'}")

if __name__ == "__main__":
    main()
