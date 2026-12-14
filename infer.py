"""Score audio clips with the submitted Track 1 system (Eqs. 1-2 of the system description).

  python infer.py --audio-dir <folder with .wav files> --out <prediction.csv> [--checkpoints <dir>] [--work-dir <dir>]

The GBM, the singing gate and all fusion constants are in system/; the 288 networks and the separator are read from
--checkpoints (default checkpoints/, files listed in checkpoints.csv); the code is in src/ and scripts/. Input: 16 kHz wav files
(file_id = file name without extension). Output: file_id,score (higher = bona fide).

Each clip is scored on its own: no statistic is computed across the input clips. Steps:
  1 read audio          2 vocal separation (GPU)          3 per-clip DSP features (CPU: Praat, openSMILE, librosa)
  4 singing gate g      5 GBM score                       6 288 networks on the original and the separated audio (GPU)
  7 fusion: F, F_v, S = (1-g)F + g F_v - delta g + beta g (ln d - 1), score = sigmoid(S/4)
Intermediate results are kept in --work-dir, so an interrupted run continues where it stopped.
"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch  # first: provides libgomp for lightgbm
import numpy as np
import pandas as pd
import soundfile as sf

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
SYS = HERE / "system"
CKPT = HERE / "checkpoints"
sys.path[:0] = [str(HERE / "src"), str(HERE / "scripts")]
from add26.data.dataset import EvalSet  # noqa: E402
from add26.models import build_model  # noqa: E402
from add26.train_utils import score_cfg  # noqa: E402

SR = 16000


# ------------------------------------------------------------------ audio banks in the work dir (float32, per file)
def write_bank(path, ids, arrays):
    lens = np.array([len(a) for a in arrays])
    np.save(f"{path}.npy", np.concatenate(arrays).astype(np.float32))
    pd.DataFrame({"file_id": ids, "offset": np.r_[0, np.cumsum(lens)[:-1]], "length": lens}).to_csv(f"{path}.csv", index=False)


class BankSource:
    """AudioSource replacement for EvalSet: returns the stored waveform of row.file_id."""

    def __init__(self, path):
        self.path = path
        self.idx = pd.read_csv(f"{path}.csv").set_index("file_id")
        self.mm = None

    def __call__(self, row):
        if self.mm is None:
            self.mm = np.load(f"{self.path}.npy", mmap_mode="r")
        r = self.idx.loc[row.file_id]
        return np.asarray(self.mm[int(r.offset):int(r.offset) + int(r.length)], np.float32)


def read_audio(man, work):
    if (work / "audio_orig.csv").exists():
        return
    xs = []
    for r in man.itertuples():
        x, sr = sf.read(r.path, dtype="float32", always_2d=True)
        if sr != SR:
            raise SystemExit(f"{r.path}: {sr} Hz; the system expects 16 kHz input")
        xs.append(x.mean(1))
    write_bank(work / "audio_orig", man.file_id, xs)


# ------------------------------------------------------------------ step 2: vocal separation
def separate_all(man, work, device):
    if (work / "audio_sep.csv").exists():
        return
    from train_sep import load_sep, separate
    torch.backends.cudnn.benchmark = False
    model = load_sep(str(CKPT / "separator_sep3.pt"), device).eval()
    src = BankSource(work / "audio_orig")
    outs = []
    with torch.no_grad():
        for i, r in enumerate(man.itertuples()):
            x = torch.from_numpy(src(r)).to(device)[None]
            n = x.shape[-1]
            pad = (-n) % SR + 512  # pad to whole seconds (+512)
            y = separate(model, torch.nn.functional.pad(x, (0, pad)))[0, :n]
            y = y.clamp(-1, 1).mul(32767).round().short().cpu().numpy()  # separated audio is kept as 16-bit
            outs.append(y.astype(np.float32) / 32768.0)
            if i % 1000 == 0:
                print(f"  separation {i}/{len(man)}", flush=True)
    write_bank(work / "audio_sep", man.file_id, outs)


# ------------------------------------------------------------------ step 3: per-clip DSP features
_SM = {}


def clip_features(args):
    fid, path, x = args
    import opensmile
    from extract_frame_tracks import COLS, HOP, tracks
    from extract_vq_features import safe as vq_safe
    from frame_stats_baseline import file_stats
    from g2_feats import file_feats
    try:
        tr = tracks(x)
    except Exception:  # failed tracks count as unvoiced/NaN
        tr = np.full((len(x) // HOP + 1, len(COLS)), np.nan, np.float32)
        tr[:, 0] = 0
    tr = tr.astype(np.float16).astype(np.float32)  # tracks are kept as float16
    if not _SM:
        _SM["eg"] = opensmile.Smile(opensmile.FeatureSet.eGeMAPSv02, opensmile.FeatureLevel.Functionals)
        _SM["cp"] = opensmile.Smile(opensmile.FeatureSet.ComParE_2016, opensmile.FeatureLevel.Functionals)
    xs = x if len(x) >= 1600 else np.tile(x, 1600 // max(len(x), 1) + 1)
    eg = _SM["eg"].process_signal(xs, SR)
    cp = _SM["cp"].process_signal(xs, SR)
    out = {"file_id": fid}
    out.update({f"egemaps:{c}": np.float32(v) for c, v in zip(eg.columns, eg.to_numpy()[0])})
    out.update({f"compare:{c}": np.float32(v) for c, v in zip(cp.columns, cp.to_numpy()[0])})
    out.update({f"vq:{k}": v for k, v in vq_safe(path).items()})
    out.update({f"frame_stats:fr_{k}": v for k, v in file_stats(tr).items()})
    out.update({f"g2:{k}": v for k, v in file_feats(x, tr).items()})
    return out


def features_all(man, work, workers):
    f = work / "features.pkl"
    if f.exists():
        return pd.read_pickle(f)
    src = BankSource(work / "audio_orig")
    items = ((r.file_id, r.path, src(r)) for r in man.itertuples())
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, o in enumerate(ex.map(clip_features, items, chunksize=4)):
            rows.append(o)
            if i % 1000 == 0:
                print(f"  features {i}/{len(man)}", flush=True)
    df = pd.DataFrame(rows).set_index("file_id")
    df.to_pickle(f)
    return df


# ------------------------------------------------------------------ steps 4-5: gate and GBM
def gate(F):
    d = json.load(open(SYS / "singing_gate.json"))
    E = F.reindex(columns=[f"g2:{c}" for c in d["feats"]]).to_numpy(float)
    E = np.where(np.isfinite(E), E, d["median"])
    return 1 / (1 + np.exp(-(((E - d["mean"]) / d["scale"]) @ np.array(d["coef"]) + d["intercept"])))


def gbm(F):
    import lightgbm as lgb
    cols = json.load(open(SYS / "gbm/columns.json"))["columns"]
    X = F.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").astype(np.float32).to_numpy()
    p = np.clip(lgb.Booster(model_file=str(SYS / "gbm/smile_gbm.txt")).predict(X), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ step 6: networks
def score_networks(man, work, runs_orig, runs_sep, device):
    out = work / "network_scores"
    out.mkdir(exist_ok=True)
    srcs = {"orig": BankSource(work / "audio_orig"), "sep": BankSource(work / "audio_sep")}
    todo = [(r, b) for r in sorted(set(runs_orig) | set(runs_sep)) for b in ("orig", "sep")
            if (b == "orig" and r in runs_orig) or (b == "sep" and r in runs_sep)]
    t0 = time.time()
    for k, (run, b) in enumerate(todo):
        o = out / f"{run}_{b}.csv"
        if o.exists():
            continue
        st = torch.load(CKPT / f"{run}.pt", map_location="cpu", weights_only=False)
        cfg = st["cfg"]
        assert not cfg.get("side"), "no submitted network uses side channels"
        model = build_model(cfg).to(device)
        model.load_state_dict({q.removeprefix("module."): v for q, v in st["model"].items() if q != "n_averaged"})
        ds = EvalSet(man[["file_id"]], cfg["data"].get("loudness_norm", True), source=srcs[b])
        score_cfg(model, ds, cfg, device)[["file_id", "score"]].to_csv(o, index=False)
        print(f"  network {k + 1}/{len(todo)} {run} {b} ({time.time() - t0:.0f} s)", flush=True)
    return lambda run, b: pd.read_csv(out / f"{run}_{b}.csv").set_index("file_id").score.reindex(man.file_id).values


# ------------------------------------------------------------------ step 7: fusion
def r12(p):
    """Scores pass between fusion stages with 12 decimals."""
    return np.array([float(f"{v:.12f}") for v in p])


def sig(z):
    return 1.0 / (1.0 + np.exp(-z / 4.0))


def to_z(p, lo):
    p = np.clip(p, lo, 1 - lo)
    return 4.0 * np.log(p / (1.0 - p))


def fuse(C, net, gbm_score, g, dur):
    sup = C["supervised"]["members"]
    wsum = sum(m["weight"] for m in sup.values())
    F_sup = {}
    for b in ("orig", "sep"):
        acc = 0.0
        for name, m in sup.items():
            s = gbm_score if m["kind"] == "gbm" else np.mean([net(r, b) for r in m["runs"]], axis=0)
            acc = acc + m["weight"] * (s - m["dev_mu"]) / m["dev_sd"]  # GBM: original audio in both branches
        F_sup[b] = to_z(r12(sig(acc / wsum)), 1e-12)
    mae = C["mae"]
    fam = lambda f, b: (np.mean([net(r, b) for r in f["runs"]], axis=0) - f["dev_mu"]) / f["dev_sd"]
    sf_ = mae["speech_families"]
    pool = (sf_["MAE-CQT"]["weight"] * (fam(sf_["MAE-CQT"], "orig") + fam(sf_["MAE-LF1"], "orig") + fam(sf_["MAE-LF2"], "orig"))
            + sf_["MAE-TDP"]["weight"] * fam(sf_["MAE-TDP"], "orig"))
    z_mae = (pool - mae["speech_pool_dev_mu"]) / mae["speech_pool_dev_sd"]
    z_sing = fam(mae["singing_family"]["MAE-Sing"], "sep")
    nsd, a, av = C["supervised_dev_sd"], C["alpha_speech"], C["alpha_singing"]
    F = to_z(r12(sig(np.clip((1 - a) * F_sup["orig"] + a * z_mae * nsd, -40, 40))), 1e-12)        # Eq. (1), F
    Fv = to_z(r12(sig(np.clip((1 - av) * F_sup["sep"] + av * z_sing * nsd, -40, 40))), 1e-12)     # Eq. (1), F_v
    s = r12(sig((1 - g) * F + g * Fv - C["delta"] * g))                                           # Eq. (2) without d
    return sig(to_z(s, 1e-7) + C["beta"] * g * (np.log(dur) - 1))                                 # + duration term


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--checkpoints", type=Path, help="folder with the files of checkpoints.csv (default: checkpoints/)")
    ap.add_argument("--work-dir", type=Path, help="intermediate results (default: <out folder>/work_<out name>)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="CPU processes for step 3")
    a = ap.parse_args()
    global CKPT
    CKPT = (a.checkpoints or CKPT).resolve()
    missing = [f for f in pd.read_csv(HERE / "checkpoints.csv").file if not (CKPT / f).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} checkpoint files missing in {CKPT} (see checkpoints.csv), e.g. {missing[0]}")
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (the networks score in bfloat16 on GPU).")
    device = torch.device("cuda")
    files = sorted(a.audio_dir.rglob("*.wav"))
    man = pd.DataFrame({"file_id": [f.stem for f in files], "path": [str(f) for f in files]})
    assert len(man) and man.file_id.is_unique, "need .wav files with unique names"
    work = a.work_dir or a.out.parent / f"work_{a.out.stem}"
    work.mkdir(parents=True, exist_ok=True)
    C = json.load(open(SYS / "constants.json"))
    print(f"{len(man)} clips; work dir {work}", flush=True)

    print("1/5 audio", flush=True); read_audio(man, work)
    print("2/5 separation", flush=True); separate_all(man, work, device)
    print("3/5 features", flush=True); F = features_all(man, work, a.workers).reindex(man.file_id)
    g, gbm_score = gate(F), gbm(F)
    dur = pd.read_csv(work / "audio_orig.csv").set_index("file_id").length.reindex(man.file_id).values / SR
    sup_runs = [r for m in C["supervised"]["members"].values() if m["runs"] for r in m["runs"]]
    mae_runs = [r for f in C["mae"]["speech_families"].values() for r in f["runs"]]
    sing_runs = C["mae"]["singing_family"]["MAE-Sing"]["runs"]
    print("4/5 networks", flush=True)
    net = score_networks(man, work, sup_runs + mae_runs, sup_runs + sing_runs, device)
    print("5/5 fusion", flush=True)
    score = fuse(C, net, gbm_score, g, dur)
    pd.DataFrame({"file_id": man.file_id, "gate_g": g, "gbm_score": gbm_score, "duration_s": dur}).to_csv(
        work / "gate_gbm_duration.csv", index=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"file_id": man.file_id, "score": score}).to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(man)} clips)")


if __name__ == "__main__":
    main()
