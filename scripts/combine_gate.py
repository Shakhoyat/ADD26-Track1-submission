"""Gated combination: singing gate g2, separated-vocals branch, offset delta (Eq. 2 without the duration term).
out = sigmoid(((1-g) F + g F_sep - delta g) / 4), F / F_sep = logit-scale scores on original / separated audio."""
import argparse, io, json, zipfile, numpy as np, pandas as pd
R=str(__import__("pathlib").Path(__file__).resolve().parents[1])+"/"
ap=argparse.ArgumentParser(); [ap.add_argument(k,required=True) for k in ("--orig","--sep","--out")]
ap.add_argument("--delta",type=float,required=True); a=ap.parse_args()
rd=lambda z: pd.read_csv(io.BytesIO(zipfile.ZipFile(z).read("prediction.csv"))).set_index("file_id").score
p=rd(a.orig); q=rd(a.sep).reindex(p.index); assert q.notna().all() and len(p)==17085
d=json.load(open(R+"systems/sing_detector_g2.json")); E=pd.read_csv(R+"data/features/g2_eval.csv").set_index("file_id").reindex(p.index)[d["feats"]].values
E=np.where(np.isfinite(E),E,d["median"]); g=1/(1+np.exp(-(((E-d["mean"])/d["scale"])@np.array(d["coef"])+d["intercept"])))
lz=lambda s: 4*np.log(s.clip(1e-12,1-1e-12)/(1-s.clip(1e-12,1-1e-12))).values
F,Fs=lz(p),lz(q); br=Fs
o=pd.DataFrame({"file_id":p.index,"score":1/(1+np.exp(-((1-g)*F+g*br-a.delta*g)/4))}); assert o.score.between(0,1).all() and o.score.notna().all()
b=io.StringIO(); o.to_csv(b,index=False,float_format="%.12f")
with zipfile.ZipFile(R+a.out,"w",zipfile.ZIP_DEFLATED) as z: z.writestr("prediction.csv",b.getvalue())
print("wrote",a.out,a.delta)
