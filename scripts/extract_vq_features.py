"""Hand-crafted voice-quality + channel features (CPU, Praat via parselmouth; no pretrained models).

  python scripts/extract_vq_features.py --split train --workers 6
Writes data/features/vq/<split>.csv (one row per file).

Feature groups (prefixes):
  f0_*    pitch level/range/dynamics           jit_/shim_/hnr_/cpp_  phonation quality
  F1..F4_* formants (Burg) + dispersion, F0-to-formant ratios (source/filter mismatch)
  tilt_*  spectral tilt / alpha ratio           rate_*  speaking-rate proxy (intensity peaks per s)
  var_*   intra-utterance variability across 1 s segments (timbre/pitch drift)
  ch_*    channel-only: spectrum of the quietest 20 % frames (channel cue)
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SR = 16000
sys.path.insert(0, str(ROOT / "src"))


def _stats(prefix, v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {f"{prefix}_{k}": np.nan for k in ("mean", "std", "p10", "p50", "p90")}
    return {f"{prefix}_mean": v.mean(), f"{prefix}_std": v.std(), f"{prefix}_p10": np.percentile(v, 10),
            f"{prefix}_p50": np.percentile(v, 50), f"{prefix}_p90": np.percentile(v, 90)}


_BANKS = []


def _sound(path):
    """Wav path, or 'bank:<file_id>' when ADD26_AUDIO_BANKS points at packed banks."""
    if str(path).startswith("bank:"):
        if not _BANKS:
            from add26.data.bank import Bank
            _BANKS.extend(Bank(p) for p in os.environ["ADD26_AUDIO_BANKS"].split(":"))
        fid = str(path)[5:]
        b = next(b for b in _BANKS if fid in b.key2row)
        return parselmouth.Sound(b.get_key(fid).astype(np.float64), sampling_frequency=SR)
    return parselmouth.Sound(str(path))


def features(path):
    snd = _sound(path)
    if snd.sampling_frequency != SR:
        snd = snd.resample(SR)
    x = snd.values[0]
    out = {"dur": snd.duration}

    # ---- pitch
    # two-pass adaptive pitch range (Hirst): floor = 0.75*q25, ceiling = 1.75*q75 of a wide first pass
    p1 = snd.to_pitch_ac(time_step=0.01, pitch_floor=50, pitch_ceiling=800).selected_array["frequency"]
    p1 = p1[p1 > 0]
    lo_f0, hi_f0 = (max(50, 0.75 * np.percentile(p1, 25)), min(800, 1.75 * np.percentile(p1, 75))) \
        if len(p1) > 10 else (60, 700)
    out["f0_floor"], out["f0_ceiling"] = lo_f0, hi_f0
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=lo_f0, pitch_ceiling=hi_f0)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    out["voiced_frac"] = voiced.mean()
    f0v = f0[voiced]
    st = 12 * np.log2(f0v / 100) if len(f0v) else np.array([])  # semitones re 100 Hz
    out.update(_stats("f0_st", st))
    out["f0_range_st"] = np.percentile(st, 95) - np.percentile(st, 5) if len(st) > 5 else np.nan
    out["f0_slope"] = np.polyfit(np.arange(len(st)), st, 1)[0] if len(st) > 5 else np.nan
    d = np.diff(st)
    out["f0_delta_abs"] = np.abs(d).mean() if len(d) > 2 else np.nan  # micro-perturbation / dynamics

    # ---- phonation quality
    pp = call(snd, "To PointProcess (periodic, cc)", lo_f0, hi_f0)
    try:
        out["jit_local"] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["jit_ppq5"] = call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
        out["shim_local"] = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        out["shim_apq5"] = call([snd, pp], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except Exception:
        out.update(jit_local=np.nan, jit_ppq5=np.nan, shim_local=np.nan, shim_apq5=np.nan)
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=lo_f0)
    hv = harm.values[0]
    out.update(_stats("hnr", hv[hv > -199]))
    try:
        # "Robust slow" fit costs ~75 s/file; least-squares straight trend is ~1000x faster
        pc = call(snd, "To PowerCepstrogram", 60, 0.01, 5000, 50)
        out["cpp"] = call(pc, "Get CPPS", "yes", 0.02, 0.0005, 60, 330, 0.05, "parabolic", 0.001, 0.05,
                          "Straight", "Least squares")
    except Exception:
        out["cpp"] = np.nan

    # ---- formants (voiced frames only)
    fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
    times = pitch.xs()
    vt = times[voiced]
    F = np.full((4, len(vt)), np.nan)
    for i in range(4):
        F[i] = [fm.get_value_at_time(i + 1, t) for t in vt]
    for i in range(4):
        out.update(_stats(f"F{i + 1}", F[i]))
    disp = (F[3] - F[0]) / 3  # formant dispersion ~ vocal-tract length cue
    out.update(_stats("Fdisp", disp))
    if len(f0v):
        out["F1_over_f0"] = np.nanmedian(F[0] / f0v)  # source/filter coupling
        out["Fdisp_over_f0"] = np.nanmedian(disp / f0v)
        out["corr_f0_F1"] = pd.Series(f0v).corr(pd.Series(F[0]))
        out["corr_f0_disp"] = pd.Series(f0v).corr(pd.Series(disp))

    # ---- spectral tilt / alpha ratio (0-1 kHz vs 1-5 kHz) on voiced frames
    spec = snd.to_spectrogram(window_length=0.025, time_step=0.01, maximum_frequency=8000)
    P = spec.values  # (freq, time)
    fr = np.linspace(0, 8000, P.shape[0])
    lo, hi, vhi = P[fr < 1000].sum(0), P[(fr >= 1000) & (fr < 5000)].sum(0), P[fr >= 5000].sum(0)
    e = P.sum(0)
    act = e > np.percentile(e, 40)
    out["tilt_alpha_db"] = np.median(10 * np.log10((hi[act] + 1e-12) / (lo[act] + 1e-12)))
    out["tilt_hf_db"] = np.median(10 * np.log10((vhi[act] + 1e-12) / (e[act] + 1e-12)))

    # ---- speaking-rate proxy: intensity peaks (syllable nuclei) per voiced second
    inten = snd.to_intensity(minimum_pitch=60, time_step=0.01).values[0]
    thr = np.median(inten)
    pk = np.sum((inten[1:-1] > inten[:-2]) & (inten[1:-1] > inten[2:]) & (inten[1:-1] > thr + 2))
    out["rate_peaks_per_s"] = pk / max(snd.duration, 1e-3)
    out["rate_peaks_per_voiced_s"] = pk / max(voiced.sum() * 0.01, 1e-3)
    out.update(_stats("int", inten))

    # ---- intra-utterance variability over 1 s segments (drift)
    seg_f0, seg_f1, seg_tilt = [], [], []
    tt = np.arange(len(e)) * 0.01
    for s0 in np.arange(0, snd.duration - 0.5, 1.0):
        m = voiced & (times >= s0) & (times < s0 + 1.0)
        if m.sum() >= 10:
            seg_f0.append(np.median(12 * np.log2(f0[m] / 100)))
            seg_f1.append(np.nanmedian([fm.get_value_at_time(1, t) for t in times[m]]))
        ms = act & (tt >= s0) & (tt < s0 + 1.0)
        if ms.sum() >= 10:
            seg_tilt.append(np.median(10 * np.log10((hi[ms] + 1e-12) / (lo[ms] + 1e-12))))
    for k, v in (("var_f0_seg", seg_f0), ("var_F1_seg", seg_f1), ("var_tilt_seg", seg_tilt)):
        out[k] = np.std(v) if len(v) >= 2 else np.nan

    # ---- channel-only: 16-band log spectrum of the quietest 20 % frames (no speech content)
    q = e <= np.percentile(e, 20)
    bands = np.array_split(np.arange(P.shape[0]), 16)
    logb = np.log10(np.stack([P[b].sum(0) for b in bands]) + 1e-12)
    chan = logb[:, q].mean(1) if q.sum() else np.full(16, np.nan)
    for i, v in enumerate(chan):
        out[f"ch_band{i:02d}"] = v
    out["ch_level_db"] = 10 * np.log10(e[q].mean() + 1e-12) if q.sum() else np.nan
    out["ch_snr_db"] = 10 * np.log10((e[act].mean() + 1e-12) / (e[q].mean() + 1e-12)) if q.sum() else np.nan
    return out


def safe(path):
    try:
        return features(path)
    except Exception as ex:  # keep row, record failure
        return {"error": repr(ex)[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    man = pd.read_csv(ROOT / "data/manifests" / f"{a.split}.csv")
    if a.limit:
        man = man.head(a.limit)
    with ProcessPoolExecutor(a.workers) as ex:
        paths = ("bank:" + man.file_id) if os.environ.get("ADD26_AUDIO_BANKS") else man.path
        rows = list(ex.map(safe, paths, chunksize=8))
    keep = [c for c in ("file_id", "label", "target") if c in man]  # eval manifests have no labels
    df = pd.concat([man[keep].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out = ROOT / "data/features/vq" / f"{a.split}{'_limit' if a.limit else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    n_err = df["error"].notna().sum() if "error" in df else 0
    print(f"wrote {out}  rows={len(df)} cols={df.shape[1]} errors={n_err}", file=sys.stderr)


if __name__ == "__main__":
    main()
