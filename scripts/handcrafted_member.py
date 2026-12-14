"""Hand-crafted member: functionals -> LR / LightGBM.

Blocks: openSMILE eGeMAPSv02 (88) + ComParE_2016 (6373) functionals (scripts/extract_smile.py), Praat voice-quality set
(data/features/vq), frame-track source-filter statistics (data/features/frame_stats).
Honest scores for every train+dev file from the two speaker-disjoint directions: train -> dev and dev -> train.

  python scripts/handcrafted_member.py                      # both directions, new experiments/v<N>
  python scripts/handcrafted_member.py --final-split eval   # fit on train+dev, score data/manifests/eval.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from add26.eval.metrics import compute_eer  # noqa: E402
from add26.utils import ROOT, create_experiment  # noqa: E402

DROP = {"file_id", "label", "target", "split", "dur"}


def load_block(name, split):
    if name in ("egemaps", "compare"):
        d = ROOT / "data/features/smile"
        cols = (d / f"{name}.cols").read_text().splitlines()
        X = pd.DataFrame(np.load(d / f"{split}_{name}.npy"), columns=[f"{name}:{c}" for c in cols])
        X.index = pd.read_csv(d / f"{split}_{name}.csv").file_id
        return X
    df = pd.read_csv(ROOT / f"data/features/{name}/{split}.csv").set_index("file_id")
    df = df[[c for c in df.columns if c not in DROP and pd.api.types.is_numeric_dtype(df[c])]]
    return df.add_prefix(f"{name}:")


def features(split, blocks):
    return pd.concat([load_block(b, split) for b in blocks], axis=1).astype(np.float32)


def fit_predict(kind, Xtr, ytr, Xte):
    if kind == "lr":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import RobustScaler
        m = make_pipeline(SimpleImputer(strategy="median"), RobustScaler(), LogisticRegression(C=0.05, max_iter=5000))
        m.fit(Xtr.clip(-1e6, 1e6), ytr)
        return m.decision_function(Xte.clip(-1e6, 1e6))
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.02, num_leaves=15, min_child_samples=40,
                           colsample_bytree=0.1 if Xtr.shape[1] > 500 else 0.5, subsample=0.8, subsample_freq=1,
                           reg_lambda=5.0, verbose=-1, n_jobs=8, random_state=0)
    m.fit(np.asarray(Xtr), ytr)
    p = np.clip(m.predict_proba(np.asarray(Xte))[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


MODELS = {  # name -> (model kind, feature blocks)
    "smile_lr": ("lr", ["egemaps", "vq", "frame_stats"]),
    "smile_gbm": ("gbm", ["egemaps", "compare", "vq", "frame_stats"]),
    "egemaps_gbm": ("gbm", ["egemaps", "vq", "frame_stats"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-split")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--exp", help="append to this experiment folder instead of creating one")
    a = ap.parse_args()
    models = {k: MODELS[k] for k in a.models.split(",")}
    man = {s: pd.read_csv(ROOT / f"data/manifests/{s}.csv") for s in ("train", "dev")}
    if a.final_split:
        out = ROOT / "systems" / a.final_split
        out.mkdir(parents=True, exist_ok=True)
        te = pd.read_csv(ROOT / f"data/manifests/{a.final_split}.csv")
        for name, (kind, blocks) in models.items():
            Xtr = pd.concat([features(s, blocks).loc[man[s].file_id] for s in ("train", "dev")])
            ytr = np.concatenate([man[s].target.values for s in ("train", "dev")])
            sc = fit_predict(kind, Xtr, ytr, features(a.final_split, blocks).loc[te.file_id])
            pd.DataFrame({"file_id": te.file_id, "score": sc}).to_csv(out / f"{name}.csv", index=False)
        return
    exp = ROOT / a.exp if a.exp else create_experiment("hand-crafted member: openSMILE eGeMAPS/ComParE + VQ + frame stats, LR/LightGBM, both directions")
    lines = []
    for name, (kind, blocks) in models.items():
        for tr, te in (("train", "dev"), ("dev", "train")):
            Xtr, Xte = features(tr, blocks).loc[man[tr].file_id], features(te, blocks).loc[man[te].file_id]
            sc = fit_predict(kind, Xtr, man[tr].target.values, Xte)
            eer = compute_eer(man[te].target.values, sc)[0]
            pd.DataFrame({"file_id": man[te].file_id, "score": sc, "target": man[te].target}).to_csv(
                exp / "scores" / f"{te}_{name}.csv", index=False)
            lines.append(f"- {name} ({kind}, {'+'.join(blocks)}, {Xtr.shape[1]} feats) {tr}->{te}: EER {eer:.2f}")
            print(lines[-1], flush=True)
    with open(exp / "NOTES.md", "a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
