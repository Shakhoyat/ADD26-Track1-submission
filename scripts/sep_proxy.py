"""Does accompaniment suppression help on the dev proxy? (dev/proxy only, no eval statistics)
Needs systems/stress/dev/run_v*/{psing,psing_m,psing_sep,psing_m_sep,clean_sep}.csv (scripts/separate_bank.py +
scripts/score.py per member). Variants (per file, using only that file's scores and its g):
  orig      F - d*g
  sep       F_sep - d*g
  avg       (F + F_sep)/2 - d*g
  gated     (1-g)*F + g*F_sep - d*g                   (separated branch only where the file looks sung)
Pooled proxy EER with class sizes and sung durations as stated in Section 10 of
the system description, sung block =
psing, psing_m (with accompaniment) or both.
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from add26.eval.metrics import compute_eer  # noqa: E402
FEATS = ["steady", "mean_run", "voiced"]
S = ROOT / "systems/stress/dev"
CONDS = ["psing", "psing_m", "psing_sep", "psing_m_sep", "clean_sep"]
mem = [d for d in sorted(S.glob("run_v*")) if d.name != "run_v1148" and all((d / f"{c}.csv").exists() for c in CONDS)]
load = lambda d, c: pd.read_csv(d / f"{c}.csv").set_index("file_id")
y = load(mem[0], "psing").target
clean = {d.name: pd.read_csv(ROOT / "experiments" / d.name[4:] / "scores/val_last.csv").set_index("file_id").score.reindex(y.index) for d in mem}


def fused(cond):
    zs = []
    for d in mem:
        c = clean[d.name]; s = c if cond == "clean" else load(d, cond).score.reindex(y.index)
        zs.append((s - c.mean()) / c.std())
    return pd.concat(zs, axis=1).mean(axis=1)


F = {c: fused(c) for c in ["clean"] + CONDS}
SL = {"clean": pd.read_csv(ROOT / "data/features/singlike_dev.csv").set_index("file_id"),
      "psing": pd.read_csv(ROOT / "data/features/singlike_stress_dev_psing.csv").set_index("file_id"),
      "psing_m": pd.read_csv(ROOT / "data/features/singlike_stress_dev_psing_m.csv").set_index("file_id")}
X = pd.concat([SL[c].reindex(y.index)[FEATS] for c in SL]).fillna(0).values
det = LogisticRegression(C=1.0, max_iter=1000).fit(X, np.r_[np.zeros(len(y)), np.ones(2 * len(y))])
G = {c: pd.Series(det.predict_proba(SL[c].reindex(y.index)[FEATS].fillna(0).values)[:, 1], index=y.index) for c in SL}
print("members", len(mem))
for c in ["clean", "clean_sep", "psing", "psing_sep", "psing_m", "psing_m_sep"]:
    print(f"  fused EER {c:12s} {compute_eer(y, F[c])[0]:.2f}")
SEP = {"clean": "clean_sep", "psing": "psing_sep", "psing_m": "psing_m_sep"}


def score(variant, cond, d):
    a, b, g = F[cond], F[SEP[cond]], G[cond]
    base = {"orig": a, "sep": b, "avg": (a + b) / 2, "gated": (1 - g) * a + g * b}[variant]
    return (base - d * g).values


rng = np.random.default_rng(0)


def pool(variant, d, sung, B=20):
    yv, e = y.values, []
    for _ in range(B):
        ps, py = [], []
        for cond, nb, nf in [("clean", 2129, 4679)] + [(c, 894 // len(sung), 9527 // len(sung)) for c in sung]:
            s = score(variant, cond, d)
            ib = rng.choice(np.where(yv == 1)[0], nb); ik = rng.choice(np.where(yv == 0)[0], nf)
            ps += [s[ib], s[ik]]; py += [np.ones(nb), np.zeros(nf)]
        e.append(compute_eer(pd.Series(np.concatenate(py)), pd.Series(np.concatenate(ps)))[0])
    return np.mean(e)


DS = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
print("\npooled proxy EER at best delta (delta)")
print(f"{'variant':8s} {'psing':>14s} {'psing_m':>14s} {'both':>14s}")
for v in ["orig", "sep", "avg", "gated"]:
    cells = []
    for sung in [("psing",), ("psing_m",), ("psing", "psing_m")]:
        r = [(pool(v, d, sung), d) for d in DS]
        e, d = min(r); cells.append(f"{e:.2f} ({d})")
    print(f"{v:8s} " + " ".join(f"{c:>14s}" for c in cells))
