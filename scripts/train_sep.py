"""Accompaniment-suppression (vocal extraction) model trained from scratch on Track 1
train data and non-speech audio.
Vocals: Track 1 TRAIN speech (data/cache/audio_train) + PSOLA-sung TRAIN copies (data/cache/psing_k*, train keys only;
dev keys excluded so the dev proxy stays clean). Accompaniment: MusicNet train bank (ext_music_mn; disjoint from
ext_music_mn_test used by the psing_m proxy) + MUSAN music (voice-screened, ext_noise_v2 kind=music).
Model: STFT (512/128) ratio-mask U-Net on log magnitude; loss = L1(log-compressed mag) - SI-SDR(wave).
  python scripts/train_sep.py --steps 20000 --out experiments/sep/sep1.pt
"""
import argparse, math, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from add26.data.bank import Bank  # noqa: E402

SR, NFFT, HOP = 16000, 512, 128


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(),
                               nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU())

    def forward(self, x):
        return self.c(x)


class SepUNet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128)):
        super().__init__()
        self.enc, self.down = nn.ModuleList(), nn.ModuleList()
        i = 1
        for c in ch:
            self.enc.append(Block(i, c)); self.down.append(nn.Conv2d(c, c, (4, 3), stride=(2, 1), padding=(1, 1))); i = c
        self.mid = Block(ch[-1], ch[-1])
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for c in reversed(ch):
            self.up.append(nn.ConvTranspose2d(i, c, (4, 3), stride=(2, 1), padding=(1, 1))); self.dec.append(Block(2 * c, c)); i = c
        self.head = nn.Conv2d(i, 1, 1)

    def forward(self, logmag):  # [B,1,F=256,T] -> mask [B,1,256,T]
        skips, x = [], logmag
        for e, d in zip(self.enc, self.down):
            x = e(x); skips.append(x); x = d(x)
        x = self.mid(x)
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            x = u(x); x = d(torch.cat([x, s], 1))
        return torch.sigmoid(self.head(x))


class SepUNetL(SepUNet):
    """Wider U-Net variant + a 2-layer BiLSTM over time at the bottleneck (sep3's convs see only ~0.3 s; separating a
    sung line from accompaniment needs longer temporal context, as in Open-Unmix / MMDenseLSTM)."""
    def __init__(self, ch=(32, 64, 128, 256), hid=256):
        super().__init__(ch)
        d = ch[-1] * (256 // 2 ** len(ch))
        self.pin, self.rnn = nn.Linear(d, hid), nn.LSTM(hid, hid, 2, batch_first=True, bidirectional=True)
        self.pout = nn.Linear(2 * hid, d)

    def forward(self, logmag):
        skips, x = [], logmag
        for e, d in zip(self.enc, self.down):
            x = e(x); skips.append(x); x = d(x)
        x = self.mid(x)
        b, c, f, t = x.shape
        h = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        h = self.pout(self.rnn(self.pin(h).float())[0])
        x = x + h.reshape(b, t, c, f).permute(0, 2, 3, 1)
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            x = u(x); x = d(torch.cat([x, s], 1))
        return torch.sigmoid(self.head(x))


ARCH = {"unet": SepUNet, "unetl": SepUNetL}


def load_sep(path, dev="cuda"):
    st = torch.load(path, map_location=dev); m = ARCH[st.get("arch", "unet")]().to(dev)
    m.load_state_dict(st["model"]); return m


def stft(x):
    return torch.stft(x, NFFT, HOP, window=torch.hann_window(NFFT, device=x.device), return_complex=True)


def istft(X, n):
    return torch.istft(X, NFFT, HOP, window=torch.hann_window(NFFT, device=X.device), length=n)


def separate(model, x):
    """x: [B,N] float waveform -> vocal estimate [B,N]. Bin 0..255 masked, Nyquist bin copied from bin 255's mask."""
    X = stft(x)
    lm = torch.log1p(cabs(X)[:, :256]).unsqueeze(1)
    m = model(lm).squeeze(1)
    m = torch.cat([m, m[:, -1:]], 1)
    return istft(X * m, x.shape[-1])


def cabs(X):  # |X| with a finite gradient at 0
    return torch.sqrt(X.real ** 2 + X.imag ** 2 + 1e-8)


def si_sdr(est, ref, eps=1e-8):
    ref = ref - ref.mean(-1, keepdim=True); est = est - est.mean(-1, keepdim=True)
    s = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    return 10 * torch.log10(s.pow(2).sum(-1) / ((est - s).pow(2).sum(-1) + eps) + eps)


class Mixer:
    def __init__(self, seg):
        self.seg = seg
        self.voc = [Bank(ROOT / "data/cache/audio_train")]
        self.voc_rows = [list(range(len(self.voc[0])))]
        for k in range(3):
            p = ROOT / f"data/cache/psing_k{k}"
            if Path(f"{p}.csv").exists():
                b = Bank(p); self.voc.append(b)
                self.voc_rows.append([i for i, key in enumerate(b.index.key) if "_train_" in key])
        self.mus = [Bank(ROOT / "data/cache/ext_music_mn")]
        nb = Bank(ROOT / "data/cache/ext_noise_v2")
        meta = pd.read_csv(ROOT / "data/cache/ext_noise_v2_meta.csv")
        self.mus_rows = [list(range(len(self.mus[0]))), [i for i in range(len(nb)) if meta.kind.iat[i] == "music"]]
        self.mus.append(nb)

    def crop(self, x):
        n = self.seg
        if len(x) < n:
            x = np.tile(x, n // max(len(x), 1) + 1)
        s = random.randrange(len(x) - n + 1)
        return x[s:s + n]

    def sample(self):
        k = 0 if random.random() < 0.4 else random.randrange(1, len(self.voc))
        v = self.crop(self.voc[k].get(random.choice(self.voc_rows[k])))
        v = v / (np.sqrt((v ** 2).mean()) + 1e-6) * 0.05
        if random.random() < 0.12:  # no accompaniment: model must pass clean vocals through
            return v + 0, v
        j = 0 if random.random() < 0.5 else 1
        m = self.crop(self.mus[j].get(random.choice(self.mus_rows[j])))
        if random.random() < 0.3:  # layer a second track (denser accompaniment)
            j2 = random.randrange(2)
            m = m + 0.6 * self.crop(self.mus[j2].get(random.choice(self.mus_rows[j2])))
        var = random.uniform(-6, 12)  # vocal-to-accompaniment ratio, dB
        m = m / (np.sqrt((m ** 2).mean()) + 1e-6) * 0.05 * 10 ** (-var / 20)
        g = 10 ** (random.uniform(-12, 6) / 20)
        mix = (v + m) * g
        peak = np.abs(mix).max()
        if peak > 0.99:
            mix, v = mix / peak * 0.99, v * g / peak * 0.99
        else:
            v = v * g
        return mix, v


class DS(torch.utils.data.IterableDataset):
    def __init__(self, seg):
        self.seg = seg

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        random.seed((w.id if w else 0) * 7919 + int(time.time() * 1000) % 100000)
        mx = Mixer(self.seg)
        while True:
            a, b = mx.sample()
            yield torch.from_numpy(a.astype(np.float32)), torch.from_numpy(b.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--seg", type=float, default=3.0); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="experiments/sep/sep1.pt"); ap.add_argument("--log", type=int, default=500)
    ap.add_argument("--arch", default="unet", choices=list(ARCH))
    ap.add_argument("--init", help="start from these weights (e.g. to resume)")
    a = ap.parse_args()
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    model = ARCH[a.arch]().to(dev)
    if a.init:
        model.load_state_dict(torch.load(ROOT / a.init, map_location=dev)["model"])
    print("params M", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    dl = iter(torch.utils.data.DataLoader(DS(int(a.seg * SR)), batch_size=a.bs, num_workers=6))
    t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        mix, voc = (t.to(dev) for t in next(dl))
        X = stft(mix)
        lm = torch.log1p(cabs(X)[:, :256]).unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m = model(lm).squeeze(1).float()
        m = torch.cat([m, m[:, -1:]], 1)
        est = istft(X * m, mix.shape[-1])
        V = stft(voc)
        l_mag = F.l1_loss(cabs(X * m).pow(0.3), cabs(V).pow(0.3))
        l_sdr = -si_sdr(est, voc).clamp(max=40).mean()
        loss = 10 * l_mag + 0.1 * l_sdr
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
        with torch.no_grad():
            run.append((l_mag.item(), -l_sdr.item(), si_sdr(mix, voc).clamp(max=40).mean().item()))
        if step % a.log == 0:
            r = np.mean(run, 0); run = []
            print(f"step {step} mag {r[0]:.4f} sisdr est {r[1]:.2f} dB (mix {r[2]:.2f}) {time.time() - t0:.0f}s", flush=True)
            torch.save({"model": model.state_dict(), "step": step, "arch": a.arch}, out)
    torch.save({"model": model.state_dict(), "step": a.steps, "arch": a.arch}, out)
    print("saved", out)


if __name__ == "__main__":
    main()
