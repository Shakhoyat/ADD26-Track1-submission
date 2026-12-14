"""Fit g2 (LR, f0+ac) on all dev clean/psing/psing_m and freeze it to systems/sing_detector_g2.json; then apply it per file."""
import importlib.util, io, json, zipfile, sys
import numpy as np, pandas as pd
R=str(__import__("pathlib").Path(__file__).resolve().parents[1])+"/"
sp = importlib.util.spec_from_file_location("g2p", R+"scripts/g2_proxy.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
orig, sepz, delta, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
fe = m.SETS["f0+ac"]; Q = m.Q; n = len(m.y)
X = np.concatenate([Q[c][fe].values for c in ("clean","psing","psing_m")]); t = np.r_[np.zeros(n), np.ones(2*n)]; w = np.r_[np.full(n,2.), np.ones(2*n)]
med = np.nanmedian(X, 0); fx = lambda a: np.where(np.isfinite(a), a, med)
mdl = m.LR(); mdl.fit(fx(X), t, logisticregression__sample_weight=w)
sc, lr = mdl[0], mdl[1]
json.dump(dict(feats=fe, median=med.tolist(), mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]), delta=delta), open(R+"systems/sing_detector_g2.json","w"), indent=1)
rd = lambda z: pd.read_csv(io.BytesIO(zipfile.ZipFile(z).read("prediction.csv"))).set_index("file_id").score
p = rd(orig); q = rd(sepz).reindex(p.index)
E = pd.read_csv(R+"data/features/g2_eval.csv").set_index("file_id").reindex(p.index)[fe]
g = mdl.predict_proba(fx(E.values))[:,1]; assert np.isfinite(g).all() and q.notna().all() and len(p)==17085
lz = lambda s: 4*np.log(s.clip(1e-12,1-1e-12)/(1-s.clip(1e-12,1-1e-12))).values
b = (1-g)*lz(p)+g*lz(q)
o = pd.DataFrame({"file_id":p.index,"score":1/(1+np.exp(-(b-delta*g)/4))}); assert o.score.between(0,1).all()
buf=io.StringIO(); o.to_csv(buf,index=False,float_format="%.12f")
with zipfile.ZipFile(R+out,"w",zipfile.ZIP_DEFLATED) as zz: zz.writestr("prediction.csv",buf.getvalue())
print("wrote",out,"coef",dict(zip(fe,lr.coef_[0].round(2))))
