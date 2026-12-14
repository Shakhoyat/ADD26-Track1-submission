"""Score the evaluation set with the frozen final system and write the submission ZIP.

  python scripts/make_submission.py --final systems/final_members.yaml --fusion systems/fusion.json \
      --manifest data/manifests/eval.csv --out systems/eval

final_members.yaml:  {member: {ckpts: [glob, ...], mode: full|crop, frames: [prefix, ...]}  or  {scores: csv}}
  ckpts: final (train+dev) checkpoints of the member; their eval scores are averaged per file.
  scores: a precomputed eval score CSV (hand-crafted member: handcrafted_member.py --final-split eval).
fusion.json: member weights and per-member z-norm statistics; the 'dev' (train -> dev)
statistics are applied to eval scores. Nothing is estimated on eval (Rule 2); each file is scored on its own (Rule 7).
Output: <out>/members/<member>.csv, <out>/prediction.csv (file_id,score; higher = genuine), <out>/submission.zip
"""
import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")


def member_scores(name, spec, manifest, out_dir, cache=None):
    if "scores" in spec:
        return pd.read_csv(ROOT / spec["scores"]).set_index("file_id").score
    ckpts = sorted(str(p) for g in spec["ckpts"] for p in ROOT.glob(g))
    assert ckpts, f"{name}: no checkpoints"
    cols = []
    for k, ck in enumerate(ckpts):
        o = out_dir / f"{name}__{k}.csv"
        c = None
        if cache is not None:  # shared per-checkpoint cache: <exp>_<ckpt stem>_<mode>_<manifest stem>.csv
            ckp = Path(ck)
            c = cache / f"{ckp.parents[1].name}_{ckp.stem}_{spec.get('mode') or 'own'}_{Path(manifest).stem}.csv"
            if c.exists() and c.stat().st_mtime >= ckp.resolve().stat().st_mtime:
                o = c
        if not o.exists():
            cmd = [PY, str(ROOT / "scripts/score.py"), "--ckpt", ck, "--manifest", str(manifest), "--out", str(o)]
            if spec.get("mode"):  # default: the checkpoint's own eval mode = the mode its dev z-stats were computed with
                cmd += ["--mode", spec["mode"]]
            if spec.get("frames"):
                cmd += ["--frames", *spec["frames"]]
            subprocess.run(cmd, check=True)
            if c is not None:
                shutil.copyfile(o, c)
        cols.append(pd.read_csv(o).set_index("file_id").score.rename(k))
    print(f"{name}: {len(ckpts)} checkpoints")
    return pd.concat(cols, axis=1).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--fusion", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", help="per-checkpoint score cache dir shared between submissions (systems/eval/cache)")
    ap.add_argument("--stats-part", default="dev", help="z-norm statistics from this OOF part (dev by default)")
    a = ap.parse_args()
    out = ROOT / a.out
    (out / "members").mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(ROOT / a.manifest)
    fz = json.load(open(ROOT / a.fusion))
    final = yaml.safe_load(open(ROOT / a.final))
    w = pd.Series(fz["weights"], dtype=float)
    missing = set(w.index) - set(final)
    assert not missing, f"members without final models: {missing}"
    st = fz["stats"][a.stats_part]
    Z = {}
    for m in w.index:
        s = member_scores(m, final[m], ROOT / a.manifest, out / "members", Path(ROOT / a.cache) if a.cache else None).reindex(man.file_id)
        assert s.notna().all(), f"{m}: {s.isna().sum()} eval files without a score"
        Z[m] = (s - st["mu"][m]) / st["sd"][m]
        if fz.get("clip", {}).get(m):  # same per-member z clip as build_final (fitted nothing on eval)
            Z[m] = Z[m].clip(-fz["clip"][m], fz["clip"][m])
    Z = pd.DataFrame(Z)
    if fz["method"] == "mean":
        fused = (Z[w.index] * w.values).sum(1) / w.sum()
    else:
        fused = Z[w.index] @ np.array(fz["coef"]) + fz["intercept"]
    # Official README: scores must lie in [0, 1]. Fixed monotonic squash (EER is rank-based, so unchanged); the
    # constant 4 is fixed a priori (no eval statistics) and keeps |z| up to ~30 away from float saturation/ties.
    sub = pd.DataFrame({"file_id": man.file_id.values, "score": 1.0 / (1.0 + np.exp(-fused.values / 4.0))})
    assert len(sub) == len(man) and sub.score.notna().all() and np.isfinite(sub.score).all()
    assert sub.score.between(0, 1).all(), "scores out of [0,1]"
    # member logits come out of bf16 autocast (~3 significant digits) -> a single member has ties; fusion breaks them
    tied = 1 - sub.score.nunique() / len(sub)
    print(f"tied scores: {tied:.1%}" + ("  (WARNING: high; bf16-quantised single member?)" if tied > 0.01 else ""))
    print("score range", sub.score.min().round(3), sub.score.max().round(3))
    sub.to_csv(out / "prediction.csv", index=False, float_format="%.12f")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "prediction.csv", "prediction.csv")
    print("wrote", out / "submission.zip", len(sub), "files")


if __name__ == "__main__":
    sys.exit(main())
