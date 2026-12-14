"""Apply the duration term of Eq. (2) (beta 0.4) to a score zip:
  score = sigmoid((4 * logit(s_base) + beta * g2 * (ln dur - 1)) / 4), g2 = frozen DSP sung detector on eval audio features.
Then zip QA (17,085 rows, eval ids, no NaN/dupes, header file_id,score).
  python scripts/apply_edur.py BASE.zip OUT.zip [beta]"""
import sys, zipfile, io
import numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import gate_utils as M

src, out = sys.argv[1], sys.argv[2]; beta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4


def read(z):
    with zipfile.ZipFile(z) as f:
        n = [x for x in f.namelist() if x.endswith(".csv") or x.endswith(".txt")][0]
        return pd.read_csv(io.BytesIO(f.read(n))).set_index("file_id").score, n


s, name = read(src)
ev = pd.read_csv("data/manifests/eval.csv").set_index("file_id")
fe = M.feats("eval"); g = pd.Series(M.g2(fe), index=fe.index).reindex(ev.index)
assert g.notna().all() and set(s.index) == set(ev.index) and len(s) == 17085 and s.notna().all() and not s.index.duplicated().any()
s = s.reindex(ev.index).clip(1e-7, 1 - 1e-7); lg = np.log(s / (1 - s))
new = 1 / (1 + np.exp(-(4 * lg + beta * g * (np.log(ev.duration) - 1)) / 4))
assert new.notna().all()
buf = io.StringIO(); pd.DataFrame({"file_id": new.index, "score": new.values}).to_csv(buf, index=False)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as f:
    f.writestr(name, buf.getvalue())
print(f"{out}: rows {len(new)}")
