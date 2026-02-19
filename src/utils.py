# src/utils.py
import numpy as np

def unpack_gpod(sar_data, variable):
    v = sar_data.variables[variable][:]
    try:
        v = np.array(v.filled(np.nan))
    except Exception:
        v = np.array(v)
    return v

def peakiness(waveforms: np.ndarray) -> np.ndarray:
    w = np.array(waveforms, dtype=float)
    w_mean = np.nanmean(w, axis=1)
    w_max = np.nanmax(w, axis=1)
    return w_max / np.where(w_mean == 0, np.nan, w_mean)

def calculate_SSD(rip: np.ndarray) -> np.ndarray:
    r = np.array(rip, dtype=float)
    return np.nanstd(r, axis=1)

def normalize_waveforms(waveforms: np.ndarray) -> np.ndarray:
    w = np.array(waveforms, dtype=float)
    denom = np.nansum(w, axis=1, keepdims=True)
    return w / np.where(denom == 0, np.nan, denom)
