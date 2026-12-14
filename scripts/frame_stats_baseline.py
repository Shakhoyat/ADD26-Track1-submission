"""Source-filter consistency statistics from the 10 ms frame tracks (data/features/frames/), train -> dev.

Imitators move F0 but the vocal tract (formants) does not follow fully. Per file we compute F0 / formant / HNR statistics,
per-frame formant-to-F0 ratios, and within-file coupling between F0 and formants (correlation and slope over voiced frames),
plus stability statistics over voiced segments. Models: logistic regression and gradient boosting, alone and together with
the per-file VQ features (data/features/vq/). Writes a new experiments/vN/ with dev scores per model (fusion members).

  python scripts/frame_stats_baseline.py                      # fit on train, score dev
  python scripts/frame_stats_baseline.py --final-split eval   # final: fit frame+VQ LR on train+dev, score data/manifests/eval.csv
                                                              # (needs data/features/{frames,vq}/eval.* from the extractors)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from add26.eval.metrics import compute_eer  # noqa: E402
from add26.utils import create_experiment  # noqa: E402


def _corr(a, b):
    return np.corrcoef(a, b)[0, 1] if len(a) > 5 and a.std() > 0 and b.std() > 0 else np.nan


def _slope(x, y):
    return np.polyfit(x, y, 1)[0] if len(x) > 5 and x.std() > 0 else np.nan


def file_stats(t):
    v = t[:, 0] > 0.5
    d = {"voiced_ratio": v.mean()}
    # voiced segments
    edges = np.diff(np.r_[0, v.astype(int), 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    d["seg_per_s"] = len(starts) / (len(t) / 100)
    seglen = ends - starts
    d["seglen_mean"] = seglen.mean() / 100 if len(seglen) else np.nan
    x = t[v]
    f0, F1, F2, F3, hnr = (x[:, i] for i in range(1, 6))
    ok = ~(np.isnan(f0) | np.isnan(F1) | np.isnan(F2) | np.isnan(F3))
    f0, F1, F2, F3, hnr_ok = f0[ok], F1[ok], F2[ok], F3[ok], hnr[ok]
    if len(f0) < 10:
        return d
    f0hz = 100 * 2 ** (f0 / 12)
    fdisp = (F3 - F1) / 2
    for name, a in [("f0", f0), ("F1", F1), ("F2", F2), ("F3", F3), ("Fdisp", fdisp)]:
        d[f"{name}_mean"], d[f"{name}_std"] = a.mean(), a.std()
    d["f0_p10"], d["f0_p50"], d["f0_p90"] = np.percentile(f0, [10, 50, 90])
    d["f0_range"] = d["f0_p90"] - d["f0_p10"]
    h = hnr[~np.isnan(hnr)]
    d["hnr_mean"], d["hnr_std"], d["hnr_p10"] = (h.mean(), h.std(), np.percentile(h, 10)) if len(h) else (np.nan,) * 3
    for name, a in [("F1", F1), ("F2", F2), ("Fdisp", fdisp)]:
        r = np.log(a / f0hz)
        d[f"log_{name}_over_f0_mean"], d[f"log_{name}_over_f0_std"] = r.mean(), r.std()
        d[f"corr_f0_{name}"] = _corr(f0, np.log(a))
        d[f"slope_{name}_on_f0"] = _slope(f0, 12 * np.log2(a))  # semitones of formant per semitone of F0
    d["corr_f0_hnr"] = _corr(f0[~np.isnan(hnr_ok)], hnr_ok[~np.isnan(hnr_ok)])
    # frame-to-frame movement on consecutive voiced frames
    idx = np.where(v)[0][ok]
    cons = np.diff(idx) == 1
    if cons.sum() > 5:
        d["f0_delta_abs"] = np.abs(np.diff(f0))[cons].mean()
        d["F2_delta_abs"] = np.abs(np.diff(F2))[cons].mean()
        d["f0_delta2_abs"] = np.abs(np.diff(f0, 2))[cons[1:] & cons[:-1]].mean() if cons.sum() > 6 else np.nan
    # stability: F0 spread inside segments vs between segment means (drift)
    seg_id = np.cumsum(np.r_[True, ~cons])
    s = pd.DataFrame({"g": seg_id, "f0": f0, "fd": fdisp}).groupby("g")
    sizes = s.size()
    big = sizes[sizes >= 5].index
    if len(big) >= 2:
        d["f0_within_seg_std"] = s.f0.std().loc[big].mean()
        d["f0_between_seg_std"] = s.f0.mean().loc[big].std()
        d["fdisp_between_seg_std"] = s.fd.mean().loc[big].std()
    return d


def stats_for(split):
    arr = np.load(ROOT / f"data/features/frames/{split}.npy", mmap_mode="r")
    idx = pd.read_csv(ROOT / f"data/features/frames/{split}.csv")
    rows = []
    for r in idx.itertuples():
        t = np.asarray(arr[r.offset:r.offset + r.length], np.float32)
        rows.append({"file_id": r.file_id, **{f"fr_{k}": v for k, v in file_stats(t).items()}})
    return pd.DataFrame(rows)


def lr_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def final(split):
    """Fit the frame+VQ logistic regression on train+dev and score `split` (no labels needed, nothing fitted on it)."""
    out = ROOT / "data/features/frame_stats"
    fs = {s: pd.read_csv(out / f"{s}.csv") for s in ("train", "dev")}
    fs[split] = stats_for(split)
    fs[split].to_csv(out / f"{split}.csv", index=False)
    vq = {s: pd.read_csv(ROOT / f"data/features/vq/{s}.csv") for s in ("train", "dev", split)}
    vq_feats = [c for c in vq["train"] if c not in ("file_id", "label", "target", "error")]
    feats = [c for c in fs["train"] if c not in ("file_id", "target")]
    both = {s: fs[s].merge(vq[s][["file_id"] + vq_feats], on="file_id") for s in fs}
    td = pd.concat([both["train"], both["dev"]], ignore_index=True)
    cols = feats + vq_feats
    m = lr_model().fit(td[cols].to_numpy(float), td.target.to_numpy())
    p = np.clip(m.predict_proba(both[split][cols].to_numpy(float))[:, 1], 1e-6, 1 - 1e-6)
    exp = create_experiment(f"final frame-stats + VQ LR fit on train+dev, scored on {split}")
    o = exp / f"scores/{split}_frame_vq_lr.csv"
    pd.DataFrame({"file_id": both[split].file_id, "score": np.log(p / (1 - p))}).to_csv(o, index=False)
    print("wrote", o, len(both[split]), "files")


def main():
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-split", help="fit on train+dev and score this split instead of the train -> dev run")
    a = ap.parse_args()
    if a.final_split:
        return final(a.final_split)
    lab = {s: pd.read_csv(ROOT / f"data/manifests/{s}.csv")[["file_id", "target"]] for s in ("train", "dev")}
    fs = {s: stats_for(s).merge(lab[s], on="file_id") for s in ("train", "dev")}
    out = ROOT / "data/features/frame_stats"
    out.mkdir(parents=True, exist_ok=True)
    for s in fs:
        fs[s].to_csv(out / f"{s}.csv", index=False)
    feats = [c for c in fs["train"] if c not in ("file_id", "target")]
    vq = {s: pd.read_csv(ROOT / f"data/features/vq/{s}.csv") for s in ("train", "dev")}
    vq_feats = [c for c in vq["train"] if c not in ("file_id", "label", "target", "error")]
    both = {s: fs[s].merge(vq[s][["file_id"] + vq_feats], on="file_id") for s in fs}

    exp = create_experiment("frame-track source-filter statistics (LR, GBDT; alone and + VQ)")
    res = {}
    # univariate dev EER (direction fixed on train)
    uni = []
    for f in feats:
        a, b = fs["train"][[f, "target"]].dropna(), fs["dev"][[f, "target"]].dropna()
        if a[f].nunique() < 3:
            continue
        sign = 1 if a[f][a.target == 1].median() >= a[f][a.target == 0].median() else -1
        uni.append((f, compute_eer(b.target, sign * b[f])[0]))
    uni = pd.DataFrame(uni, columns=["feature", "eer_dev"]).sort_values("eer_dev")
    uni.to_csv(exp / "scores/univariate_dev.csv", index=False)
    print(uni.head(12).to_string(index=False))

    models = {
        "lr": lr_model,
        "gbdt": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                       l2_regularization=1.0, random_state=0),
    }
    for gname, data, cols in [("frame", fs, feats), ("frame_vq", both, feats + vq_feats)]:
        Xtr, ytr = data["train"][cols].to_numpy(float), data["train"].target.to_numpy()
        Xdv, ydv = data["dev"][cols].to_numpy(float), data["dev"].target.to_numpy()
        for mname, make in models.items():
            m = make().fit(Xtr, ytr)
            p = np.clip(m.predict_proba(Xdv)[:, 1], 1e-6, 1 - 1e-6)
            sc = np.log(p / (1 - p))
            e = compute_eer(ydv, sc)[0]
            res[f"{gname}_{mname}"] = round(float(e), 2)
            pd.DataFrame({"file_id": data["dev"].file_id, "score": sc, "target": ydv}).to_csv(
                exp / f"scores/dev_{gname}_{mname}.csv", index=False)
            print(f"{gname:9s} {mname:5s} dev EER {e:.2f}")
    (exp / "logs/results.json").write_text(json.dumps(res, indent=2))
    with open(exp / "NOTES.md", "a") as f:
        f.write("".join(f"- {k}: {v}\n" for k, v in res.items()))
    print(exp.name, res)


if __name__ == "__main__":
    main()
