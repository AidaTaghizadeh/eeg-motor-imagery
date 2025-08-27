import argparse, shutil
from pathlib import Path
from tqdm import tqdm
from mne.datasets import eegbci
from mne.io import read_raw_edf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="+", required=True, help="subject IDs, e.g. 1 2 3")
    ap.add_argument("--runs", type=int, nargs="+", default=[3,4,7,8,11,12], help="run IDs to fetch")
    ap.add_argument("--out", type=str, default="data/raw/eegbci", help="output directory")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for subj in args.subjects:
        print(f"Subject {subj:03d}")
        files = eegbci.load_data(subj, args.runs)
        subj_dir = out_root
        subj_dir.mkdir(parents=True, exist_ok=True)
        for src in tqdm(files):
            src = Path(src)
            # keep EEGBCI default filename (e.g., S001R03.edf)
            dst = subj_dir / src.name
            if dst.exists():
                continue
            shutil.copy2(src, dst)

    print(f"Done. Files saved under: {out_root.resolve()}")

if __name__ == "__main__":
    main()
