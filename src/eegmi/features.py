import numpy as np
from scipy.signal import welch

def bandpower_welch(x, sf, fmin, fmax):
    f, pxx = welch(x, fs=sf, nperseg=int(sf*2), noverlap=int(sf*1))
    sel = (f >= fmin) & (f <= fmax)
    return np.trapz(pxx[sel], f[sel])

def spectral_entropy(x, sf, fmin=0.5, fmax=40.0):
    f, pxx = welch(x, fs=sf, nperseg=int(sf*2), noverlap=int(sf*1))
    sel = (f >= fmin) & (f <= fmax)
    p = pxx[sel]
    p = p / (p.sum() + 1e-12)
    return -(p * np.log(p + 1e-12)).sum()

def hjorth_params(x):
    dx = np.diff(x)
    ddx = np.diff(dx)
    var0 = np.var(x) + 1e-12
    var1 = np.var(dx) + 1e-12
    var2 = np.var(ddx) + 1e-12
    activity = var0
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / (mobility + 1e-12)
    return activity, mobility, complexity

def sliding_windows(data, sf, window_sec=2.0, step_sec=1.0):
    # data: (n_channels, n_samples)
    win = int(window_sec * sf)
    step = int(step_sec * sf)
    idx = []
    for start in range(0, data.shape[1]-win+1, step):
        idx.append((start, start+win))
    return idx

def extract_window_features(raw, window_sec=2.0, step_sec=1.0, bands=None):
    if bands is None:
        bands = {"delta":(0.5,4), "theta":(4,8), "alpha":(8,12), "beta":(15,30)}
    sf = raw.info["sfreq"]
    data = raw.get_data()  # (n_channels, n_times)
    idx = sliding_windows(data, sf, window_sec, step_sec)

    rows = []
    for (a,b) in idx:
        x = data[:, a:b]  # (n_channels, win)
        feat_row = []
        for ch in range(x.shape[0]):
            seg = x[ch]
            total_bp = bandpower_welch(seg, sf, 0.5, 40.0) + 1e-12
            # bandpowers
            for lo,hi in bands.values():
                bp = bandpower_welch(seg, sf, lo, hi)
                feat_row += [bp, np.log(bp/total_bp)]
            # extras
            se = spectral_entropy(seg, sf)
            h_act, h_mob, h_com = hjorth_params(seg)
            feat_row += [se, h_act, h_mob, h_com, np.mean(seg), np.std(seg)]
        rows.append(feat_row)

    # feature names
    names = []
    for ch in range(data.shape[0]):
        for band in bands.keys():
            names += [f"ch{ch+1}_{band}_bp", f"ch{ch+1}_{band}_rel"]
        names += [f"ch{ch+1}_specent","ch{ch+1}_hjorth_act","ch{ch+1}_hjorth_mob","ch{ch+1}_hjorth_com",
                  f"ch{ch+1}_mean", f"ch{ch+1}_std"]
    X = np.array(rows, dtype=float)
    return X, names, idx
