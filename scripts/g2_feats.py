"""Richer singing/accompaniment descriptors for a better g (physical DSP features, per file, no cross-file stats).
All features are ratios/medians over 2.9 s windows (psing copies are capped at 2.9 s, so duration must not leak).
  python scripts/g2_feats.py <name> <audio_bank> <frames_prefix> [sep_bank]   -> data/features/g2_<name>.csv"""
import sys, warnings
import numpy as np, pandas as pd, librosa
from multiprocessing import Pool
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
W, H = 290, 46400
def runs(v):
    d = np.diff(np.r_[0, v.astype(int), 0]); return np.where(d == -1)[0] - np.where(d == 1)[0]
def win(x, tr):
    v = tr[:, 0] > .5; f0 = tr[:, 1].astype(float); r = runs(v)
    o = dict(voiced=v.mean(), mean_run=r.mean() / 100 if len(r) else 0, steady=0, steady2=0, notelen=0, slope=np.nan, gram=np.nan, pconc=np.nan)
    st, tot, st2 = 0, 0, 0
    flat = np.zeros(len(v), bool)
    for i in range(6, len(v) - 6):
        if v[i-6:i+7].all():
            s = f0[i-6:i+7]; rg = np.nanmax(s) - np.nanmin(s); tot += 1; st += rg < .7; st2 += rg < 1.2; flat[i] = rg < 1.0
    o["steady"] = st / max(tot, 1); o["steady2"] = st2 / max(tot, 1)
    nr = runs(flat); o["notelen"] = nr.sum() / len(v)
    fv = f0[v & np.isfinite(f0)]
    if len(fv) > 20:
        d = np.abs(np.diff(f0))[v[1:] & v[:-1]]; o["slope"] = np.nanmedian(d)
        h = np.histogram(fv - np.floor(fv.min()), bins=np.arange(0, 40, 1.))[0] / len(fv); o["pconc"] = np.sort(h)[-3:].sum()
        ph = np.exp(2j * np.pi * fv); o["gram"] = np.abs(ph.mean())
        o["f0_range"] = np.percentile(fv, 95) - np.percentile(fv, 5)
    S = np.abs(librosa.stft(x, n_fft=512, hop_length=160)) ** 2; f = np.arange(257) * 31.25
    e = S.sum(0) + 1e-10; db = 10 * np.log10(e)
    o["dyn"] = np.percentile(db, 90) - np.percentile(db, 10); o["dyn50"] = np.percentile(db, 50) - np.percentile(db, 5)
    o["low"] = np.log10(S[f < 120].sum() / e.sum() + 1e-6)
    Hm, P = librosa.decompose.hpss(S); o["perc"] = P.sum() / (Hm.sum() + P.sum() + 1e-10)
    lm = np.log(S[4:] + 1e-8 * S.max()); fl = np.maximum(np.diff(lm, axis=1), 0).mean(0)
    o["flux"] = fl.mean() / (lm.std() + 1e-6)
    cc = librosa.feature.chroma_stft(S=S, sr=16000, n_fft=512, tuning=0); o["chromastab"] = np.mean(np.sum(cc[:, 10:] * cc[:, :-10], 0) / (np.linalg.norm(cc[:, 10:], axis=0) * np.linalg.norm(cc[:, :-10], axis=0) + 1e-9))
    nv = ~v[:S.shape[1]] if len(v) >= S.shape[1] else ~np.r_[v, np.zeros(S.shape[1] - len(v), bool)]
    o["gapdb"] = np.median(db[nv]) - np.percentile(db, 90) if nv.sum() > 5 else np.nan  # level in unvoiced gaps (backing fills them)
    return o
def file_feats(x, tr):
    """Gate descriptors of one file: x float32 audio, tr its frame tracks (float32 view of the float16 tracks)."""
    rows = []
    n = max(1, round(len(x) / H)) if len(x) > H else 1
    for i in range(min(n, 4)):
        a = x[i*H:(i+1)*H]; b = tr[i*W:(i+1)*W]
        if len(a) < 1600 or len(b) < 14: continue
        rows.append(win(a, b))
    return pd.DataFrame(rows).mean().to_dict() if rows else {}
def work(k):
    r = AI.loc[k]; x = np.asarray(A[int(r.offset):int(r.offset) + int(r.length)], np.float32) / 32768
    t = TI.loc[k]; tr = np.asarray(T[int(t.offset):int(t.offset) + int(t.length)], np.float32)
    return {**file_feats(x, tr), "file_id": k}
if __name__ == "__main__":
    name, bank, frames = sys.argv[1:4]
    A = np.load(f"{bank}.npy", mmap_mode="r"); AI = pd.read_csv(f"{bank}.csv").set_index("key")
    T = np.load(f"{frames}.npy", mmap_mode="r"); TI = pd.read_csv(f"{frames}.csv").set_index("file_id")
    ks = [k for k in AI.index if k in TI.index]
    with Pool(14) as p: df = pd.DataFrame(p.map(work, ks, chunksize=32))
    df.to_csv(ROOT / f"data/features/g2_{name}.csv", index=False); print(name, df.shape, df.isna().mean().max())
