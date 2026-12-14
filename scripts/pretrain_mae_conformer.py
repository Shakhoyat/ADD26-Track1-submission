"""From-scratch masked spectrogram modelling (Audio-MAE) on Track 1 audio only.
Stage 1: Pretrain 6-layer Conformer2D on masked LogMel+CQT reconstruction (no labels, no external speech, no eval audio).
Saves compatible checkpoint at <out>/mae_backbone.pt for scripts/train.py --init (Stage 2B low-LR fine-tuning).
"""
import argparse, math, os, sys, time, yaml
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from add26.models import build_model  # noqa: E402
from add26.data.dataset import TrainSet, EvalSet  # noqa: E402
from add26.data.bank import Bank  # noqa: E402
from add26.data.augment import Augmenter  # noqa: E402


def make_span_mask(B_sz, F_dim, T_dim, time_ratio=0.50, freq_ratio=0.20, mode="span", mask_ratio=0.80, device="cuda"):
    """mode='span': contiguous time-span + freq band (~60%). mode='random': unstructured Audio-MAE masking (e.g. 80%)."""
    if mode == "random":
        # Patch-level (4x4 time-freq blocks) or pixel unstructured 80% masking per Audio-MAE (2207.06405)
        pf, pt = max(1, F_dim // 4), max(1, T_dim // 4)
        m_small = (torch.rand(B_sz, 1, pf, pt, device=device) < mask_ratio).float()
        return F.interpolate(m_small, size=(F_dim, T_dim), mode="nearest").squeeze(1).bool()
    mask = torch.zeros(B_sz, F_dim, T_dim, dtype=torch.bool, device=device)
    for b in range(B_sz):
        # Time spans of length 6..16 frames (~60-160 ms, ~1 syllable)
        target_t = int(T_dim * time_ratio)
        covered = 0
        while covered < target_t:
            span = int(torch.randint(6, 17, (1,)).item())
            s = int(torch.randint(0, max(1, T_dim - span + 1), (1,)).item())
            mask[b, :, s:s + span] = True
            covered = int(mask[b, 0].sum().item())
        # Random frequency band masks (1-2 bands covering ~freq_ratio)
        f_span = max(4, int(F_dim * freq_ratio))
        fs = int(torch.randint(0, max(1, F_dim - f_span + 1), (1,)).item())
        mask[b, fs:fs + f_span, :] = True
    return mask


class MAEDecoder(nn.Module):
    def __init__(self, dim, f_dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, f_dim))

    def forward(self, h_last, target_T):  # h_last: (B, T', D) -> (B, F, T)
        y = self.net(h_last).transpose(1, 2)  # (B, F, T')
        return F.interpolate(y, size=target_T, mode="linear", align_corners=False)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ssl1_conformer2d_ft.yaml")
    ap.add_argument("--train", default=None)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--crop-sec", type=float, default=3.0)
    ap.add_argument("--mask-mode", default="span", choices=["span", "random"])
    ap.add_argument("--mask-ratio", type=float, default=0.80)
    ap.add_argument("--mae-aug-music", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="experiments/mae")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-span-mask", action="store_true",
                    help="build span masks on CPU and move once (avoids per-span CUDA .item() syncs; same distribution, "
                         "not bit-identical RNG). Default off so resumed runs stay identical.")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg = yaml.safe_load(open(ROOT / a.config))
    out_dir = ROOT / a.out; out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    tr_df = pd.read_csv(ROOT / (a.train or cfg["data"]["train"]))
    va_df = pd.read_csv(ROOT / cfg["data"]["val"])
    bk_tr = Bank(ROOT / "data/cache/audio_train")
    bk_dv = Bank(ROOT / "data/cache/audio_dev")
    def read_audio(r):
        return bk_tr.get_key(r.file_id) if "_train_" in r.file_id else bk_dv.get_key(r.file_id)
    aug_cfg = {"pitch_p": 0.4, "pitch_cents": 300, "tempo_p": 0.2, "codec_p": 0.2}
    if a.mae_aug_music:
        aug_cfg.update({"noise_p": 0.5, "noise_snr": {"noise": [0, 18], "music": [0, 18]}, "rir_p": 0.4,
                        "noise_bank": "data/cache/ext_noise_v2", "rir_bank": "data/cache/ext_rir"})
    aug = Augmenter(aug_cfg)
    tr = TrainSet(tr_df, crop_sec=a.crop_sec, augmenter=aug, loudness_norm=True, source=read_audio)
    dl = DataLoader(tr, batch_size=32, shuffle=True, num_workers=8, drop_last=True, pin_memory=True, persistent_workers=True)

    model = build_model(cfg).to(dev)
    f_dim = model.frontend.out_dim
    dec = MAEDecoder(model.backbone.frame_dim, f_dim).to(dev)
    mask_tok = nn.Parameter(torch.zeros(1, f_dim, 1, device=dev))

    params = list(model.backbone.parameters()) + list(dec.parameters()) + [mask_tok]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs * len(dl)), eta_min=1e-5)

    start_ep = 1
    ckpt_path = out_dir / "mae_ckpt.pt"
    if a.resume and ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); dec.load_state_dict(st["dec"])
        mask_tok.data.copy_(st["mask_tok"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start_ep = int(st["epoch"]) + 1
        print(f"Resumed MAE from epoch {start_ep - 1}", flush=True)

    print(f"Audio-MAE pretraining: {len(tr_df)} clips, {a.epochs} epochs, f_dim={f_dim} (start ep {start_ep})", flush=True)
    for ep in range(start_ep, a.epochs + 1):
        model.train(); dec.train(); t0 = time.time(); tot = 0.0; nb = 0
        for wav, _ in dl:
            wav = wav.to(dev, non_blocking=True)
            with torch.no_grad():
                spec = model.frontend(wav)  # (B, F, T)
                if getattr(model, "rfn", None) is not None:
                    spec = model.rfn(spec)
                # Per-sample normalize target spectrogram for stable L1+MSE reconstruction
                mu_s = spec.mean(dim=-1, keepdim=True)
                sd_s = spec.std(dim=-1, keepdim=True) + 1e-5
                target = (spec - mu_s) / sd_s
            if a.cpu_span_mask and a.mask_mode == "span":
                mask = make_span_mask(target.shape[0], target.shape[1], target.shape[2], 0.50, 0.20, a.mask_mode,
                                      a.mask_ratio, "cpu").to(dev, non_blocking=True)
            else:
                mask = make_span_mask(target.shape[0], target.shape[1], target.shape[2], 0.50, 0.20, a.mask_mode, a.mask_ratio, dev)
            masked = torch.where(mask, mask_tok.expand_as(target), target)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs = model.backbone.forward_features(masked)
                pred = dec(outs[-1], target.shape[-1])
                diff = (pred - target)[mask]
                loss = F.l1_loss(pred[mask], target[mask]) + 0.5 * (diff * diff).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step(); sched.step()
            tot += float(loss.item()); nb += 1
            if a.smoke and nb >= 2:
                print(f"SMOKE OK: loss={tot/nb:.4f}", flush=True)
                return
        if ep == 1 or ep % 10 == 0 or ep == a.epochs:
            print(f"ep {ep:03d}/{a.epochs}: mae_loss={tot/nb:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if ep % 25 == 0 or ep == a.epochs:
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep}, out_dir / "mae_backbone.pt")
            torch.save({"model": model.state_dict(), "dec": dec.state_dict(), "mask_tok": mask_tok.data,
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep}, ckpt_path)

    print(f"Saved {out_dir / 'mae_backbone.pt'}", flush=True)


if __name__ == "__main__":
    main()
