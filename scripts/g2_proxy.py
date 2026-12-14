"""Out-of-fold check of the g2 gate (grouped by file) on the dev proxy, including a generator not used to fit it."""
import numpy as np, pandas as pd, io, contextlib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "scripts/sep_proxy.py").read_text().split("rng = np.random")[0]
ns = {"__file__": str(ROOT / "scripts/sep_proxy.py")}
with contextlib.redirect_stdout(io.StringIO()): exec(src, ns)
F, G, y, eer, SEP = ns["F"], ns["G"], ns["y"], ns["compute_eer"], ns["SEP"]; yv = y.values
Q = {c: pd.read_csv(ROOT / f"data/features/g2_{n}.csv").set_index("file_id").reindex(y.index) for c, n in
     [("clean","dev"),("psing","psing"),("psing_m","psing_m"),("sing","sing"),("music10","music10")]}
B3 = ["steady","mean_run","voiced"]; F0 = B3 + ["steady2","notelen","slope","gram","pconc","f0_range"]
AC = ["dyn","dyn50","gapdb","chromastab","flux","perc"]
SETS = {"b3w": B3, "f0": F0, "f0+ac": F0 + AC, "ac": AC}
fold = np.random.default_rng(3).permutation(len(y)) % 5
def oof(feats, mk, neg_music=False):
    g = {c: np.zeros(len(y)) for c in Q}
    for k in range(5):
        tr, te = fold != k, fold == k
        X = [Q["clean"][feats].values[tr], Q["psing"][feats].values[tr], Q["psing_m"][feats].values[tr]]; t = [np.zeros(tr.sum()), np.ones(tr.sum()), np.ones(tr.sum())]
        w = [np.ones(tr.sum()) * 2, np.ones(tr.sum()), np.ones(tr.sum())]
        if neg_music: X.append(Q["music10"][feats].values[tr]); t.append(np.zeros(tr.sum())); w[0] = w[0] / 2; w.append(np.ones(tr.sum()))
        med = np.nanmedian(np.concatenate(X), 0); fx = lambda a: np.where(np.isfinite(a), a, med)
        m = mk()
        try: m.fit(fx(np.concatenate(X)), np.concatenate(t), sample_weight=np.concatenate(w))
        except ValueError: m.fit(fx(np.concatenate(X)), np.concatenate(t), logisticregression__sample_weight=np.concatenate(w))
        for c in Q: g[c][te] = m.predict_proba(fx(Q[c][feats].values[te]))[:, 1]
    return {c: pd.Series(v, index=y.index) for c, v in g.items()}
LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
GB = lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.06, l2_regularization=5)
DR = {}
for s in (("psing",),("psing_m",),("psing","psing_m")):
    r = np.random.default_rng(5); DR[s] = []
    for _ in range(25): DR[s].append([(c, np.r_[r.choice(np.where(yv==1)[0],nb), r.choice(np.where(yv==0)[0],nf)]) for c,nb,nf in [("clean",2129,4679)]+[(c,894//len(s),9527//len(s)) for c in s]])
DS = (.25,.5,.75,1,1.25,1.5,2)
def pool(g, sep, d, s):
    b = {c: ((1-g[c])*F[c]+g[c]*F[SEP[c]] if sep else F[c]) - d*g[c] for c in ("clean",)+s}
    b = {c: v.values for c, v in b.items()}
    return np.mean([eer(pd.Series(np.concatenate([yv[i] for _, i in dr])), pd.Series(np.concatenate([b[c][i] for c, i in dr])))[0] for dr in DR[s]])
def rep(n, g):
    auc = lambda c: roc_auc_score(np.r_[np.zeros(len(y)), np.ones(len(y))], np.r_[g["clean"], g[c]])
    ho = f"AUC psing {auc('psing'):.3f} psing_m {auc('psing_m'):.3f} " + (f"| held-out gen sing {auc('sing'):.3f}, music10 {auc('music10'):.3f}" if "sing" in g else "")
    print(f"{n:16s} {ho}")
    for sep in (0, 1):
        print("    ", "gated" if sep else "orig ", "  ".join("%s %.2f@%.2f" % ("+".join(s), *min((pool(g, sep, d, s), d) for d in DS)) for s in DR), flush=True)
if __name__ == "__main__":
    rep("current g", G)
    for n, fe in SETS.items(): rep(n + " LR", oof(fe, LR))
    for n in ("f0", "f0+ac"): rep(n + " GB", oof(SETS[n], GB))
    rep("f0+ac GB negmus", oof(SETS["f0+ac"], GB, True)); rep("f0+ac LR negmus", oof(SETS["f0+ac"], LR, True))
