"""Frame-level voice-production tracks (10 ms grid, aligned with the 10 ms model frames) for frame-level aux targets.

Per frame k (time k*10 ms): voiced (0/1), f0 in semitones re 100 Hz, F1, F2, F3 (Hz), HNR (dB).
Unvoiced frames: f0/F1-3/HNR = NaN (masked in the loss). Same two-pass adaptive pitch range as extract_vq_features.py.
Output (SSD): data/features/frames/{split}.npy float16 (sum_frames, 6) + {split}.csv (file_id, offset, length).

  python scripts/extract_frame_tracks.py --split train --workers 12
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SR, HOP = 16000, 160
COLS = ["voiced", "f0_st", "F1", "F2", "F3", "hnr"]


def tracks(x):
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=SR)
    n_frames = len(x) // HOP + 1  # = frames of a centred STFT with hop 160
    grid = np.arange(n_frames) * HOP / SR
    p1 = snd.to_pitch_ac(time_step=0.01, pitch_floor=50, pitch_ceiling=800).selected_array["frequency"]
    p1 = p1[p1 > 0]
    lo, hi = (max(50, 0.75 * np.percentile(p1, 25)), min(800, 1.75 * np.percentile(p1, 75))) if len(p1) > 10 else (60, 700)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=lo, pitch_ceiling=hi)
    pt, f0 = pitch.xs(), pitch.selected_array["frequency"]
    out = np.full((n_frames, len(COLS)), np.nan, np.float32)
    if len(pt) == 0:
        out[:, 0] = 0
        return out
    # nearest Praat frame for each grid point (Praat frames are 10 ms apart, offset by half a window)
    idx = np.clip(np.round((grid - pt[0]) / 0.01).astype(int), 0, len(pt) - 1)
    inside = (grid >= pt[0] - 0.005) & (grid <= pt[-1] + 0.005)
    v = (f0[idx] > 0) & inside
    out[:, 0] = v
    out[v, 1] = 12 * np.log2(f0[idx][v] / 100)
    fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
    for i in range(3):
        vals = np.array([fm.get_value_at_time(i + 1, t) for t in grid[v]], np.float32)
        out[v, 2 + i] = vals
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=lo)
    hx, hv = harm.xs(), harm.values[0]
    if len(hx):
        hi_ = np.clip(np.round((grid - hx[0]) / 0.01).astype(int), 0, len(hx) - 1)
        h = hv[hi_]
        out[v, 5] = np.where(h[v] > -199, h[v], np.nan)
    return out


def work(args):
    fid, x = args
    try:
        return fid, tracks(x)
    except Exception as e:  # keep going; all-NaN targets are masked
        print("FAIL", fid, e, flush=True)
        r = np.full((len(x) // HOP + 1, len(COLS)), np.nan, np.float32)
        r[:, 0] = 0
        return fid, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from add26.data.dataset import AudioSource
    man = pd.read_csv(ROOT / f"data/manifests/{a.split}.csv")
    if a.limit:
        man = man.head(a.limit)
    src = AudioSource(ROOT / "data/cache")
    items = ((r.file_id, src(r)) for r in man.itertuples())  # float32 in [-1, 1]
    outs = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (fid, t) in enumerate(ex.map(work, items, chunksize=4)):
            outs[fid] = t
            if k % 500 == 0:
                print(k, flush=True)
    arrs = [outs[f] for f in man.file_id]
    lens = np.array([len(t) for t in arrs])
    od = ROOT / "data/features/frames"
    od.mkdir(parents=True, exist_ok=True)
    np.save(od / f"{a.split}.npy", np.concatenate(arrs).astype(np.float16))
    pd.DataFrame({"file_id": man.file_id, "offset": np.r_[0, np.cumsum(lens)[:-1]], "length": lens}).to_csv(
        od / f"{a.split}.csv", index=False)
    cat = np.concatenate(arrs)
    print("frames", len(cat), "voiced", np.nanmean(cat[:, 0]).round(3), "NaN share", np.isnan(cat[:, 1:]).mean(0).round(3))


if __name__ == "__main__":
    main()
