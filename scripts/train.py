"""Train one model; every run creates a new experiments/v<N>/ folder.

  python scripts/train.py --config configs/h5_c8c2_pitch_codec.yaml --note "h5 seed0" [--seed 1]
  Reverse direction (dev -> train):  --train data/manifests/dev.csv --val data/manifests/train.csv
Resume (default): if an UNFINISHED experiment with the same note and the same resolved config has
checkpoints/resume.pt (written every epoch), training continues there instead of starting a new v<N>. This lets an
interrupted run continue where it stopped. --no-resume starts fresh.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less cache bloat when 2 jobs share the GPU
# torch/OpenMP default to one thread per core in EVERY process (main + 10 loader workers x 4 jobs): load 65 on 32
# cores and 5.5x slower epochs (H5f0 recipe 22.7 -> 123-131 s). Cap the intra-op pools; workers get 1 thread.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import torch  # noqa: E402
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from add26.data.augment import Augmenter  # noqa: E402
from add26.data.dataset import SR, AudioSource, DynamicChunkSampler, EvalSet, FrameBank, TrainSet  # noqa: E402
from add26.eval.metrics import compute_eer, shortcut_report  # noqa: E402
from add26.models import build_model  # noqa: E402
from add26.train_utils import SAM, bn_recalibrate, make_ema, score_cfg  # noqa: E402
from add26.utils import ROOT, create_experiment, load_config, seed_everything  # noqa: E402


def find_resumable(note, cfg):
    """Latest unfinished experiment with this exact note, an identical resolved config and a resume.pt."""
    want = {k: v for k, v in cfg.items() if not k.startswith("_")}
    for d in sorted((ROOT / "experiments").glob("v*/"), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else -1,
                    reverse=True):
        nf, cf = d / "NOTES.md", d / "config.resolved.yaml"
        if (d / "summary.json").exists() or not nf.exists() or not cf.exists():
            continue
        if f"- note: {note}\n" not in nf.read_text() or not (d / "checkpoints" / "resume.pt").exists():
            continue
        have = {k: v for k, v in (yaml.safe_load(cf.read_text()) or {}).items() if not k.startswith("_")}
        if have == want:
            return d
    return None



def safe_save(obj, path, retries=3):
    """torch.save through an in-memory buffer + one plain write + atomic replace, with retries. Direct torch.save onto
    the F: drvfs mount occasionally fails mid-file ("unexpected pos ...")."""
    import io
    path = Path(path)
    buf = io.BytesIO()
    torch.save(obj, buf)
    data = buf.getbuffer()
    for k in range(retries):
        try:
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            return True
        except OSError as e:
            print(f"save {path.name} failed (try {k + 1}/{retries}): {e}", flush=True)
            time.sleep(5)
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--note", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--train")
    ap.add_argument("--val")
    ap.add_argument("--epochs", type=int, help="override (e.g. smoke test)")
    ap.add_argument("--limit", type=int, help="use only N train/val files (smoke test)")
    ap.add_argument("--no-resume", action="store_true", help="never continue an unfinished run with the same note")
    ap.add_argument("--llrd", type=float, help="layer-wise LR decay for Conformer2D backbones (overrides train.llrd; 1 = off)")
    ap.add_argument("--init", help="initialise from this checkpoint (fine-tuning); a Linear->cosine head keeps fc weight")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.train:
        cfg["data"]["train"] = a.train
    if a.val:
        cfg["data"]["val"] = a.val
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    exp = None if a.no_resume else find_resumable(a.note, cfg)
    if exp is None:
        exp = create_experiment(a.note, a.config)
        (exp / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("experiment:", exp)

    seed_everything(cfg.get("seed", 0))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, t = cfg["data"], cfg["train"]
    tr_df = pd.read_csv(ROOT / d["train"])
    va_df = pd.read_csv(ROOT / d["val"])
    if a.limit:
        tr_df, va_df = tr_df.sample(a.limit, random_state=0), va_df.sample(a.limit, random_state=0)
    def _bank(v):
        return [str(ROOT / x) for x in v] if isinstance(v, (list, tuple)) else str(ROOT / v)
    aug = Augmenter({k: (_bank(v) if k.endswith("_bank") else v) for k, v in (cfg.get("aug") or {}).items()})
    src = AudioSource(ROOT / "data/cache")
    print("audio banks:", [b.prefix for b in src.banks] or "none (reading wavs from F:)")
    ax = cfg.get("aux")  # {weight: 0.1, features: [...]} regress per-file voice-quality features from the embedding
    aux_arr = None
    if ax:
        vq = pd.concat([pd.read_csv(ROOT / "data/features/vq" / f"{s}.csv") for s in ("train", "dev")]).set_index("file_id")
        A = vq.loc[tr_df.file_id, ax["features"]].astype("float64")
        med, iqr = A.median(), (A.quantile(0.75) - A.quantile(0.25)).replace(0, 1.0)  # stats from the TRAIN split only
        aux_arr = ((A - med) / iqr).clip(-5, 5).to_numpy(np.float32)
        print(f"aux targets: {len(ax['features'])} features, missing {np.isnan(aux_arr).mean():.1%}")
    axf = cfg.get("aux_frame")  # D5b: {weight: 0.1} regress frame-level voiced/F0/F1-F3/HNR tracks from ECAPA frames
    side = cfg.get("side")  # {dim: 6} frame tracks as extra input channels (needs eval.mode full)
    fbank = fnorm = None
    if axf or side:
        fbank = FrameBank([ROOT / "data/features/frames" / s for s in ("train", "dev")])
        Tr = np.concatenate([fbank.get(f) for f in tr_df.file_id])[:, 1:].astype(np.float64)  # TRAIN split stats only
        med = np.nanmedian(Tr, 0)
        iqr = np.nanpercentile(Tr, 75, 0) - np.nanpercentile(Tr, 25, 0)
        fnorm = (med.astype(np.float32), np.where(iqr > 0, iqr, 1.0).astype(np.float32))
        cfg["_frame_norm"] = [fnorm[0].tolist(), fnorm[1].tolist()]  # saved with the checkpoint for scoring
        (exp / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print("frame aux: median", med.round(2), "iqr", iqr.round(2))
    kd = cfg.get("kd")  # {alpha: 0.5, column: soft} teacher P(genuine) column in the TRAIN manifest
    soft_arr = tr_df[kd.get("column", "soft")].to_numpy(np.float32) if kd else None
    tr = TrainSet(tr_df, d.get("crop_sec", 4.0), aug, d.get("loudness_norm", True), source=src, aux=aux_arr, soft=soft_arr,
                  frames=fbank, frame_norm=fnorm)
    if cfg.get("consist") and not cfg["consist"].get("short"):
        assert aux_arr is None and soft_arr is None, "consist: no aux/kd targets"
        tr.pair = True
    if side:
        assert (cfg.get("eval") or {}).get("mode") == "full", "side channels need eval.mode full"
    va = EvalSet(va_df, d.get("loudness_norm", True), source=src, frames=fbank if side else None, frame_norm=fnorm)
    def wif(w):
        torch.set_num_threads(1)
        seed_everything(cfg.get("seed", 0) * 1000 + w + int(time.time()) % 997)
    dyn = d.get("dynamic_chunk")  # {min_sec: 1, max_sec: 6}: per-batch chunk length, no padding
    if dyn:
        bsamp = DynamicChunkSampler(tr_df.duration.values, tr_df.target.values, t["batch_size"], dyn.get("min_sec", 1.0),
                                    dyn.get("max_sec", 6.0), t.get("balanced", True), seed=cfg.get("seed", 0))
        dl = DataLoader(tr, batch_sampler=bsamp, num_workers=t.get("num_workers", 6), pin_memory=True,
                        persistent_workers=t.get("num_workers", 6) > 0, worker_init_fn=wif)
    else:
        sampler = tr.f0_balanced_sampler() if t.get("f0_balanced") else (tr.balanced_sampler() if t.get("balanced", True) else None)
        dl = DataLoader(tr, batch_size=t["batch_size"], sampler=sampler, shuffle=sampler is None,
                        num_workers=t.get("num_workers", 6), drop_last=True, pin_memory=True,
                        persistent_workers=t.get("num_workers", 6) > 0, worker_init_fn=wif)

    model = build_model(cfg).to(dev)
    if a.init:
        st0 = torch.load(a.init, map_location="cpu", weights_only=False)["model"]
        st0 = {k.removeprefix("module."): v for k, v in st0.items() if k != "n_averaged"}
        own = model.state_dict()
        st0 = {k: v for k, v in st0.items() if k in own and own[k].shape == v.shape}
        print("init from", a.init, model.load_state_dict(st0, strict=False))
        with open(exp / "NOTES.md", "a") as f:
            f.write(f"- init: {a.init}\n")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M")
    aux_head = None
    params = list(model.parameters())
    if ax:  # separate head (not in the model state_dict, so scoring code is unchanged)
        model.eval()  # probe embedding size without touching BatchNorm statistics
        with torch.no_grad():
            emb_dim = model(torch.zeros(2, int(d.get("crop_sec", 4.0) * SR), device=dev))[0].shape[1]
        model.train()
        aux_head = torch.nn.Linear(emb_dim, len(ax["features"])).to(dev)
        params += list(aux_head.parameters())
    frame_head = None
    if axf:
        frame_head = torch.nn.Conv1d(model.backbone.frame_dim, 6, 1).to(dev)
        params += list(frame_head.parameters())
    opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t.get("optimizer", "adam")]
    okw = dict(lr=t["lr"], weight_decay=t.get("wd", 1e-4))
    sam = t.get("sam")
    llrd = a.llrd if a.llrd is not None else t.get("llrd", 1.0)
    if llrd != 1.0:  # layer-wise lr decay: stem+proj lr*llrd^(L+1), blocks[i] lr*llrd^(L-i), rest lr
        assert not sam, "llrd with SAM not supported"
        bb = getattr(model, "backbone", None)
        assert bb is not None and hasattr(bb, "blocks") and hasattr(bb, "stem"), "llrd needs a backbone with stem/blocks"
        L = len(bb.blocks); scale = {}
        for n, p_ in model.named_parameters():
            if n.startswith(("backbone.stem.", "backbone.proj.")):
                scale[id(p_)] = llrd ** (L + 1)
            elif n.startswith("backbone.blocks."):
                scale[id(p_)] = llrd ** (L - int(n.split(".")[2]))
        groups = {}
        for p_ in params:
            groups.setdefault(scale.get(id(p_), 1.0), []).append(p_)
        params = [{"params": ps, "lr": t["lr"] * k} for k, ps in sorted(groups.items())]
        print("llrd", llrd, "groups:", [(round(g["lr"] / t["lr"], 4), sum(p_.numel() for p_ in g["params"])) for g in params])
        with open(exp / "NOTES.md", "a") as f:
            f.write(f"- llrd: {llrd} (stem+proj x{llrd ** (L + 1):.4f}, blocks x{llrd ** L:.4f}..x{llrd:.4f}, head x1)\n")
    opt = SAM(params, opt_cls, rho=sam["rho"], adaptive=sam.get("adaptive", False), **okw) if sam \
        else opt_cls(params, **okw)
    base_opt = opt.base_optimizer if sam else opt
    steps = t["epochs"] * len(dl)
    warm = int(t.get("warmup_epochs", 1) * len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        base_opt, lambda s: (s + 1) / max(1, warm) if s < warm else
        t.get("min_lr_ratio", 0.01) + (1 - t.get("min_lr_ratio", 0.01)) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    ema = make_ema(model, t["ema"]) if t.get("ema") else None
    ls = t.get("label_smoothing", 0.0)
    mg = cfg.get("margin")  # {a: 0.06, b: 0.14} with head {type: cosine, scale: 15}
    crop_n = int(d.get("crop_sec", 4.0) * SR)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")

    hd = cfg.get("head") or {}
    oc = hd if hd.get("type") == "oc" else None  # {type: oc, alpha: 20, m_real: 0.9, m_fake: 0.2}
    mix = t.get("mixup")  # {p: 0.5, alpha: 0.4}: waveform mixup within the batch, loss = lam*L(y) + (1-lam)*L(y_perm)

    def cls_loss(lg, yy):
        if oc:  # OC-Softmax on s = cos(x, w) (logits are [-s, s] * scale/2, scale 2 -> s = logit1)
            s_ = lg[:, 1]
            z = torch.where(yy == 1, oc.get("m_real", 0.9) - s_, s_ - oc.get("m_fake", 0.2))
            return F.softplus(oc.get("alpha", 20.0) * z).mean()
        return F.cross_entropy(lg, yy, label_smoothing=ls)

    cons = cfg.get("consist")  # {weight: 1.0}: CE on clean + sung views, + w * KL(sg(p_clean) || p_sung)

    def compute_loss(wav, y, aux_t, fr_t=None, soft_t=None):
        if wav.dim() == 3:  # paired views (B, 2, n)
            B = wav.shape[0]
            with torch.autocast(**amp):
                _, logits = model(wav.transpose(0, 1).reshape(2 * B, -1))  # [all clean; all sung] (a plain reshape would interleave the views and misalign labels)
            lg = logits.float()
            lc, ls_ = lg[:B], lg[B:]
            ce = 0.5 * (cls_loss(lc, y) + cls_loss(ls_, y))
            kl = F.kl_div(F.log_softmax(ls_, -1), F.softmax(lc.detach(), -1), reduction="batchmean")
            return ce + cons.get("weight", 1.0) * kl
        if cons and cons.get("short") and model.training and not side:  # optional long->short self-distillation:
            # CE on the long crop + a random short sub-crop of it, + w * KL(sg(p_long) || p_short)
            lo, hi = cons["short"]; ns = int(SR * random.uniform(lo, hi)); n = wav.shape[1]
            if ns < n:
                o = random.randint(0, n - ns)
                with torch.autocast(**amp):
                    _, lL = model(wav); _, lS = model(wav[:, o:o + ns])
                lL, lS = lL.float(), lS.float()
                ce = 0.5 * (cls_loss(lL, y) + cls_loss(lS, y))
                kl = F.kl_div(F.log_softmax(lS, -1), F.softmax(lL.detach(), -1), reduction="batchmean")
                return ce + cons.get("weight", 1.0) * kl
        y2, lam = None, 1.0
        if mix and model.training and random.random() < mix.get("p", 0.5):
            lam = float(np.random.beta(mix.get("alpha", 0.4), mix.get("alpha", 0.4)))
            perm = torch.randperm(wav.shape[0], device=wav.device)
            wav, y2 = lam * wav + (1 - lam) * wav[perm], y[perm]
            aux_t = None  # aux voice-quality targets are not defined for a mixture
        with torch.autocast(**amp):
            if side:  # (B, T, 6) normalised tracks, NaN = unvoiced -> 0
                emb, logits = model(wav, side=torch.nan_to_num(fr_t, nan=0.0).transpose(1, 2))
            else:
                emb, logits = model(wav)
            lg = logits.float()
            if mg:  # duration-scaled additive margin (AASIST2): m = a * chunk_sec + b, on the target-class logit
                m = mg.get("a", 0.06) * wav.shape[1] / SR + mg.get("b", 0.14)
                lg = lg - (cfg["head"].get("scale", 15.0) * m) * F.one_hot(y, 2).float()
            loss = cls_loss(lg, y) if y2 is None else lam * cls_loss(lg, y) + (1 - lam) * cls_loss(lg, y2)
            if soft_t is not None:  # distillation: soft targets [1-p, p] from the (honest, out-of-split) teacher
                tgt = torch.cat([1 - soft_t, soft_t], 1)
                loss = (1 - kd.get("alpha", 0.5)) * loss + kd.get("alpha", 0.5) * F.cross_entropy(lg, tgt)
            if aux_head is not None and aux_t is not None:
                pred = aux_head(emb.float()).float()
                m = ~torch.isnan(aux_t)
                loss = loss + ax.get("weight", 0.1) * F.smooth_l1_loss(pred[m], aux_t[m])
            if frame_head is not None:
                fp = frame_head(model.backbone.frames.float()).float().transpose(1, 2)  # (B, T, 6)
                assert fp.shape[1] == fr_t.shape[1], (fp.shape, fr_t.shape)
                lv = F.binary_cross_entropy_with_logits(fp[..., 0], fr_t[..., 0])
                m = ~torch.isnan(fr_t[..., 1:])
                lr_ = F.smooth_l1_loss(fp[..., 1:][m], fr_t[..., 1:][m]) if m.any() else fp.sum() * 0
                loss = loss + axf.get("weight", 0.1) * (lv + lr_)
        return loss

    log, best, start = [], (1e9, -1), 1
    rp = exp / "checkpoints" / "resume.pt"
    if rp.exists():
        R = torch.load(rp, map_location="cpu", weights_only=False)
        model.load_state_dict(R["model"])
        if ema is not None:
            ema.load_state_dict(R["ema"])
        base_opt.load_state_dict(R["opt"])
        sched.load_state_dict(R["sched"])
        for h, k in ((aux_head, "aux_head"), (frame_head, "frame_head")):
            if h is not None:
                h.load_state_dict(R[k])
        log, best, start = R["log"], tuple(R["best"]), R["epoch"] + 1
        random.setstate(R["rng"]["py"]), np.random.set_state(R["rng"]["np"]), torch.set_rng_state(R["rng"]["torch"])
        if dev.type == "cuda" and R["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(R["rng"]["cuda"])
        print(f"RESUMED {exp.name} after epoch {R['epoch']}", flush=True)
        with open(exp / "NOTES.md", "a") as f:
            f.write(f"- resumed after epoch {R['epoch']} ({time.strftime('%Y-%m-%d %H:%M')})\n")
    for ep in range(start, t["epochs"] + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for batch in dl:
            wav, y = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
            aux_t = batch[2].to(dev, non_blocking=True) if len(batch) > 2 and batch[2].numel() else None
            fr_t = batch[3].to(dev, non_blocking=True) if len(batch) > 3 and batch[3].numel() else None
            soft_t = batch[4].to(dev, non_blocking=True) if len(batch) > 4 else None
            loss = compute_loss(wav, y, aux_t, fr_t, soft_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if sam:
                opt.first_step()
                loss2 = compute_loss(wav, y, aux_t, fr_t, soft_t)
                opt.zero_grad(set_to_none=True)
                loss2.backward()
                opt.second_step()
            else:
                opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot, nb = tot + loss.item(), nb + 1
        eval_model = ema.module if ema is not None else model
        if t.get("bn_recal"):  # {bn_recal: 50}: re-estimate BN statistics for the weights that are evaluated/saved
            bn_recalibrate(eval_model, dl, dev, int(t["bn_recal"]))
        if ep % t.get("eval_every", 1) == 0 or ep == t["epochs"]:
            sc = score_cfg(eval_model, va, cfg, dev)
            eer, _ = compute_eer(sc.target, sc.score)
            if dev.type == "cuda":
                torch.cuda.empty_cache()  # release eval buffers (GPU is shared by parallel jobs)
        else:
            sc, eer = None, float("nan")
        rec = dict(epoch=ep, loss=tot / max(nb, 1), val_eer=eer, lr=sched.get_last_lr()[0], sec=time.time() - t0)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        state = {"model": eval_model.state_dict(), "cfg": cfg, "epoch": ep}
        assert safe_save(state, exp / "checkpoints" / "last.pt"), "could not write last.pt"
        if sc is not None and eer < best[0]:
            best = (eer, ep)
            if t.get("save_best", True):  # fold runs: last epoch only (no selection on the held-out fold)
                safe_save(state, exp / "checkpoints" / "best.pt")
            sc.merge(va_df[["file_id", "duration", "rms_db"]], on="file_id").to_csv(exp / "scores" / "val_best.csv", index=False)
        if sc is not None and ep == t["epochs"]:
            sc.merge(va_df[["file_id", "duration", "rms_db"]], on="file_id").to_csv(exp / "scores" / "val_last.csv", index=False)
        pd.DataFrame(log).to_csv(exp / "logs" / "train_log.csv", index=False)
        if ep < t["epochs"]:  # full training state for resume after an interruption; atomic replace
            R = dict(model=model.state_dict(), ema=ema.state_dict() if ema is not None else None,
                     opt=base_opt.state_dict(), sched=sched.state_dict(), epoch=ep, log=log, best=list(best),
                     aux_head=aux_head.state_dict() if aux_head is not None else None,
                     frame_head=frame_head.state_dict() if frame_head is not None else None,
                     rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                              cuda=torch.cuda.get_rng_state_all() if dev.type == "cuda" else None))
            if not safe_save(R, rp):  # resume is a convenience: never let it kill the run
                print("WARNING: resume.pt not written this epoch", flush=True)
    rp.unlink(missing_ok=True)

    last = pd.read_csv(exp / "scores" / "val_last.csv")
    summary = dict(best_eer=best[0], best_epoch=best[1], last_eer=log[-1]["val_eer"], params_M=n_params / 1e6,
                   **shortcut_report(last))
    (exp / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(exp / "NOTES.md", "a") as f:
        f.write(f"- val: {d['val']}\n- last-epoch EER: {summary['last_eer']:.2f}\n"
                f"- best EER: {best[0]:.2f} (epoch {best[1]}; optimistic, selected on val)\n"
                f"- shortcut corr: {json.dumps({k: round(v, 3) for k, v in summary.items() if k.startswith('spearman')})}\n")
    print("summary:", summary)


if __name__ == "__main__":
    main()
