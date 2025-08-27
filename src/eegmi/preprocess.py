import mne
import numpy as np
from .paths import RAW

def load_raw_edf(path, l_freq=7.0, h_freq=30.0, resample=128, notch=60.0, ref='average'):
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    try:
        raw.set_montage("standard_1020", match_case=False, on_missing="ignore")
    except Exception:
        pass
    if notch:
        raw.notch_filter(notch, verbose=False)
    raw.filter(l_freq, h_freq, verbose=False)
    if ref == 'average':
        raw.set_eeg_reference('average', projection=False, verbose=False)
    if resample:
        raw.resample(resample, npad="auto")
    return raw
