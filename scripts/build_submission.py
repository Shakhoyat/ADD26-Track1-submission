"""Builder of the final submission file (Eqs. 1-2 of the system description).

Inputs: the fused supervised-ensemble scores (19 types) on original and separated audio, and 36 MAE Conformer
checkpoints trained on train+dev:
- Speech branch: 24 checkpoints, 6 each of MAE-CQT, MAE-LF1, MAE-LF2, MAE-TDP; standardisation statistics from the
  development (train -> dev) runs on dev.
- Singing branch: 12 MAE-Sing checkpoints on separated audio.
- Gated combination with combine_gate.py (delta 0.75), then apply_edur.py (beta 0.4). No statistic of eval data.
"""
import argparse
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import build_final as B  # noqa: E402

PY = sys.executable
# fused supervised-ensemble eval scores (output of build_bundle.sh) on original / separated audio
SUP_ORIG = ROOT / "submissions/t1/bundle/REF/orig/submission.zip"
SUP_SEP = ROOT / "submissions/t1/bundle/REF/sep/submission.zip"
# per-checkpoint eval score files of the MAE networks (two storage folders)
CACHE_A = ROOT / "systems/eval/mae_scores"
CACHE_B = ROOT / "systems/eval/cache"


def rd_zip(zpath):
    """Read prediction.csv from a submission zip indexed by file_id."""
    return pd.read_csv(io.BytesIO(zipfile.ZipFile(zpath).read("prediction.csv"))).set_index("file_id").score


def prob_to_z(s):
    """Invert apply_edur / write_submission logistic transform (scale 4.0)."""
    p = s.clip(1e-12, 1.0 - 1e-12)
    return 4.0 * np.log(p / (1.0 - p))


def write_zip(idx, z_score, out_zip):
    """Write validated 17,085-row submission zip in probability space."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    prob = 1.0 / (1.0 + np.exp(-np.clip(z_score, -40.0, 40.0) / 4.0))
    df = pd.DataFrame({"file_id": idx, "score": prob})
    assert len(df) == 17085 and df.score.notna().all() and df.score.between(0, 1).all()
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format="%.12f")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("prediction.csv", buf.getvalue())


def load_mae_score(run_id, suffix):
    """Load cached final-run eval or eval_sep prediction CSV."""
    p_a = CACHE_A / f"{run_id}_{suffix}.csv"
    p_b = CACHE_B / f"{run_id}_last_own_{suffix}.csv"
    p = p_a if p_a.exists() else p_b
    assert p.exists(), f"Missing score file for {run_id} ({suffix}): tried {p_a} and {p_b}"
    return pd.read_csv(p).set_index("file_id").score


def fit_on_dev(w_fd):
    """Fit all family stats, clean pool scale, and sup_sd strictly on dev (no eval statistic)."""
    spec = yaml.safe_load(open(ROOT / "configs/supervised_spec.yaml"))
    w_m = {m: float(s.get("weight", 1)) for m, s in spec.items()}
    clip = {m: float(s["clip"]) for m, s in spec.items() if s.get("clip")}
    p1 = {m: B._paths(s["p1"], "scores/val_last.csv") for m, s in spec.items()}
    _, mu, sd, _ = B._fused_eer(p1, w_m, clip=clip)
    Z, y_ser = {}, None
    for m, paths in p1.items():
        sc = pd.concat([pd.read_csv(p).set_index("file_id").score for p in paths], axis=1).mean(axis=1)
        y_ser = pd.read_csv(paths[0]).set_index("file_id").target if y_ser is None else y_ser
        z = (sc.reindex(y_ser.index) - mu[m]) / sd[m]
        Z[m] = z.clip(-clip[m], clip[m]) if m in clip else z

    fids = y_ser.index
    F_sup = (sum(Z[m] * w_m[m] for m in w_m) / sum(w_m.values())).values
    sup_sd = float(F_sup.std())

    def p1_fam(runs):
        s = pd.concat(
            [pd.read_csv(ROOT / f"experiments/{r}/scores/val_last.csv").set_index("file_id").score for r in runs],
            axis=1,
        ).mean(axis=1).reindex(fids)
        assert s.notna().all(), f"NaN dev scores in {runs}"
        m, st = float(s.mean()), float(s.std() + 1e-9)
        return m, st, ((s.values - m) / st)

    mu1, sd1, s1 = p1_fam(["v5007", "v5008", "v5017", "v5018"])
    mu2, sd2, s2 = p1_fam(["v5009", "v5010", "v5019", "v5021"])
    mup, sdp, sp = p1_fam(["v5026", "v5028"])
    mufd, sdfd, sfd = p1_fam(["tdp_dev_s0", "tdp_dev_s1", "tdp_dev_s2", "tdp_dev_s3"])
    mus, sds, _ = p1_fam(["v5039", "v5040"])

    r = (1.0 - w_fd) / 3.0
    pool_raw = r * (s1 + s2 + sp) + w_fd * sfd
    mu_pool, sd_pool = float(pool_raw.mean()), float(pool_raw.std() + 1e-9)
    print(
        f"dev stats (no eval statistic): w_fd={w_fd:.2f} | sup_sd={sup_sd:.4f} | "
        f"pool=(mu={mu_pool:+.4f}, sd={sd_pool:.4f})",
        flush=True,
    )
    return (mu1, sd1), (mu2, sd2), (mup, sdp), (mufd, sdfd), (mus, sds), (mu_pool, sd_pool), sup_sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha-sp", type=float, required=True)
    ap.add_argument("--w-fd", type=float, required=True)
    ap.add_argument("--alpha-sep", type=float, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    s1_st, s2_st, pt2_st, fd_st, sep_st, (mu_pool, sd_pool), sup_sd = fit_on_dev(a.w_fd)

    mae_cqt = ["v5011", "v5012", "v5013", "v5041", "v5043", "v5045"]
    mae_lf1 = ["v5014", "v5015", "v5016", "v5048", "v5050", "v5052"]
    mae_lf2 = ["v5046", "v5049", "v5051", "v5053", "v7001", "v7002"]
    mae_tdp = ["v7005", "v5083", "v5085", "v5088", "v5090", "v5091"]
    mae_sing = [
        "v5042", "v5044", "v5047", "v5065", "v5067", "v5068",
        "v5081", "v5082", "v5084", "v5086", "v5087", "v5089",
    ]
    assert len(mae_cqt) + len(mae_lf1) + len(mae_lf2) + len(mae_tdp) + len(mae_sing) == 36

    p_orig = rd_zip(SUP_ORIG)
    p_sep = rd_zip(SUP_SEP).reindex(p_orig.index)
    idx = p_orig.index
    eval_df = pd.read_csv(ROOT / "data/manifests/eval.csv").set_index("file_id").reindex(idx)

    def fam_eval(runs, suffix, mu, sd):
        arr = [load_mae_score(r, suffix).reindex(idx) for r in runs]
        assert all(len(s) == 17085 and s.notna().all() for s in arr), f"Bad eval cache in {runs} ({suffix})"
        return (np.mean([s.values for s in arr], axis=0) - mu) / sd

    r = (1.0 - a.w_fd) / 3.0
    ssl_orig_raw = (
        r * (
            fam_eval(mae_cqt, "eval", *s1_st)
            + fam_eval(mae_lf1, "eval", *s2_st)
            + fam_eval(mae_lf2, "eval", *pt2_st)
        )
        + a.w_fd * fam_eval(mae_tdp, "eval", *fd_st)
    )
    ssl_orig = (ssl_orig_raw - mu_pool) / sd_pool
    ssl_sep = fam_eval(mae_sing, "eval_sep", *sep_st)

    ref_orig_z = prob_to_z(p_orig).values
    ref_sep_z = prob_to_z(p_sep).values

    blend_orig = (1.0 - a.alpha_sp) * ref_orig_z + a.alpha_sp * (ssl_orig * sup_sd)
    blend_sep = (1.0 - a.alpha_sep) * ref_sep_z + a.alpha_sep * (ssl_sep * sup_sd)

    work_dir = a.work_dir if a.work_dir.is_absolute() else (ROOT / a.work_dir)
    out_zip = a.out if a.out.is_absolute() else (ROOT / a.out)
    z_orig = work_dir / "orig/submission.zip"
    z_sep = work_dir / "sep/submission.zip"
    write_zip(idx, blend_orig, z_orig)
    write_zip(idx, blend_sep, z_sep)

    d075 = work_dir / "gated_d075.zip"
    subprocess.run(
        [PY, str(ROOT / "scripts/combine_gate.py"), "--orig", str(z_orig), "--sep", str(z_sep),
         "--delta", "0.75", "--out", str(d075.relative_to(ROOT))],
        check=True, cwd=ROOT,
    )
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [PY, str(ROOT / "scripts/apply_edur.py"), str(d075.relative_to(ROOT)), str(out_zip.relative_to(ROOT)), "0.4"],
        check=True, cwd=ROOT,
    )

    out_s = rd_zip(out_zip)
    assert len(out_s) == 17085 and (out_s.index == eval_df.index.values).all()
    assert out_s.notna().all() and out_s.between(0, 1).all()
    print(
        f"QA PASS: {out_zip} | rows={len(out_s)} | [{out_s.min():.5f}, {out_s.max():.5f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
