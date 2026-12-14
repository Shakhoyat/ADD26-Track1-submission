"""GPU feature front-ends (waveform (B, T) -> (B, F, frames)), with optional SpecAugment during training."""
import torch
import torch.nn as nn
import torchaudio

SR = 16000


class SpecAugment(nn.Module):
    def __init__(self, freq_mask=8, time_mask=20, n_freq=2, n_time=2, low_p=0.0, low_bins=12):
        super().__init__()
        self.low_p, self.low_bins = low_p, low_bins  # drop the 0-0.8 kHz (F0) region with prob low_p
        self.f = nn.ModuleList([torchaudio.transforms.FrequencyMasking(freq_mask, iid_masks=True) for _ in range(n_freq)])
        self.t = nn.ModuleList([torchaudio.transforms.TimeMasking(time_mask, iid_masks=True) for _ in range(n_time)])

    def forward(self, x):  # (B, F, T)
        if self.low_p > 0:
            keep = (torch.rand(x.shape[0], 1, 1, device=x.device) >= self.low_p).to(x.dtype)
            x = torch.cat([x[:, :self.low_bins] * keep, x[:, self.low_bins:]], 1)
        x = x.unsqueeze(1)
        for m in [*self.f, *self.t]:
            x = m(x)
        return x.squeeze(1)


class LogMel(nn.Module):
    def __init__(self, n_mels=80, win_ms=25, hop_ms=10, n_fft=512, f_max=8000, f_min=0.0):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            SR, n_fft=n_fft, win_length=int(SR * win_ms / 1000), hop_length=int(SR * hop_ms / 1000),
            n_mels=n_mels, f_min=f_min, f_max=f_max, window_fn=torch.hamming_window)
        self.out_dim = n_mels

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            m = torch.log(self.mel(x.float()) + 1e-6)
        return m - m.mean(-1, keepdim=True)  # per-utterance CMN


class LinearSpec(nn.Module):
    """Log-magnitude STFT; a long window (e.g. 64 ms) gives harmonic / F0 resolution."""

    def __init__(self, win_ms=64, hop_ms=10, n_fft=1024, max_bins=None):
        super().__init__()
        self.spec = torchaudio.transforms.Spectrogram(n_fft=n_fft, win_length=int(SR * win_ms / 1000),
                                                      hop_length=int(SR * hop_ms / 1000), power=2,
                                                      window_fn=torch.hamming_window)
        self.max_bins = max_bins or n_fft // 2 + 1
        self.out_dim = self.max_bins

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            s = torch.log(self.spec(x.float())[:, : self.max_bins] + 1e-6)
        return s - s.mean(-1, keepdim=True)


class LFCC(nn.Module):
    """LFCC + delta + delta-delta (ASVspoof style)."""

    def __init__(self, n_lfcc=20, n_filter=70, win_ms=20, hop_ms=10, n_fft=512, deltas=True):
        super().__init__()
        self.lfcc = torchaudio.transforms.LFCC(
            SR, n_filter=n_filter, n_lfcc=n_lfcc,
            speckwargs=dict(n_fft=n_fft, win_length=int(SR * win_ms / 1000), hop_length=int(SR * hop_ms / 1000),
                            window_fn=torch.hamming_window))
        self.deltas = deltas
        self.out_dim = n_lfcc * (3 if deltas else 1)

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            c = self.lfcc(x.float())
            if self.deltas:
                d1 = torchaudio.functional.compute_deltas(c)
                c = torch.cat([c, d1, torchaudio.functional.compute_deltas(d1)], 1)
        return c


class CQT(nn.Module):
    """Log-magnitude constant-Q transform by direct convolution with complex time-domain kernels (Brown 1991 /
    nnAudio-style, no learned weights). Bin k: f_k = fmin * 2^(k/bpo), window length Q * SR / f_k (Hann), hop 10 ms.
    Frame count = T // hop + 1 (centred), like the STFT front-ends."""

    def __init__(self, fmin=30.0, bins_per_octave=24, n_bins=192, hop_ms=10, max_len=None):
        super().__init__()
        import numpy as np
        Q = 1.0 / (2 ** (1.0 / bins_per_octave) - 1)
        freqs = fmin * 2.0 ** (np.arange(n_bins) / bins_per_octave)
        lens = np.ceil(Q * SR / freqs).astype(int)
        L = int(max_len or lens.max())
        L += 1 - L % 2
        ker = np.zeros((n_bins, L), dtype=np.complex64)
        for k, (f, n) in enumerate(zip(freqs, np.minimum(lens, L))):
            t = np.arange(n) - (n - 1) / 2
            w = np.hanning(n) / n
            s = (L - n) // 2
            ker[k, s:s + n] = w * np.exp(2j * np.pi * f * t / SR)
        self.register_buffer("kr", torch.from_numpy(ker.real.copy()).unsqueeze(1), persistent=False)
        self.register_buffer("ki", torch.from_numpy(ker.imag.copy()).unsqueeze(1), persistent=False)
        self.hop, self.pad = int(SR * hop_ms / 1000), L // 2
        self.out_dim = n_bins

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            x = torch.nn.functional.pad(x.float().unsqueeze(1), (self.pad, self.pad))
            re = torch.nn.functional.conv1d(x, self.kr, stride=self.hop)
            im = torch.nn.functional.conv1d(x, self.ki, stride=self.hop)
            c = torch.log(re ** 2 + im ** 2 + 1e-8)
        return c - c.mean(-1, keepdim=True)


class LogGammatone(nn.Module):
    """Log ERB-spaced gammatone filterbank energies (STFT-domain approximation of a 4th-order gammatone: power response
    (1 + ((f - fc) / b)^2)^-n, b = 1.019 ERB(fc)). Auditory filterbanks beat mel/LFCC by 2-4 EER points on human-imitated
    speech from scratch (Zaman & Unoki 2025-26, GCFB+VGG 18.6 vs LCNN-mel 22.6); broader low-frequency resolution than mel."""

    def __init__(self, n_filters=80, win_ms=25, hop_ms=10, n_fft=512, f_min=50.0, f_max=8000.0, order=4):
        super().__init__()
        self.spec = torchaudio.transforms.Spectrogram(n_fft=n_fft, win_length=int(SR * win_ms / 1000),
                                                      hop_length=int(SR * hop_ms / 1000), power=2,
                                                      window_fn=torch.hamming_window)
        erb = lambda f: 21.4 * torch.log10(1 + 0.00437 * f)  # noqa: E731  ERB-rate scale
        inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437  # noqa: E731
        fc = inv(torch.linspace(float(erb(torch.tensor(f_min))), float(erb(torch.tensor(f_max))), n_filters))
        b = 1.019 * 24.7 * (4.37 * fc / 1000 + 1)
        f = torch.linspace(0, SR / 2, n_fft // 2 + 1)
        w = (1 + ((f[None] - fc[:, None]) / b[:, None]) ** 2) ** (-order)
        self.register_buffer("fb", w / w.sum(1, keepdim=True))
        self.out_dim = n_filters

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            g = torch.log(torch.matmul(self.fb, self.spec(x.float())) + 1e-6)
        return g - g.mean(-1, keepdim=True)


class SincBank(nn.Module):
    """AASIST's raw-waveform front-end fed to a 1-D backbone: FIXED mel-spaced sinc band-pass bank (n_filters,
    kernel ~8 ms like AASIST's first_conv=128), |.|, then max (AASIST-style) or mean pooling to a 10 ms hop, log, CMN.
    Tests whether AASIST's robustness to phase-vocoder singing comes from its short-kernel raw front-end."""

    def __init__(self, n_filters=70, kernel=129, hop_ms=10, pool="max", learn=False):
        super().__init__()
        from ..models.aasist import CONV
        c = CONV(out_channels=n_filters, kernel_size=kernel)
        bp = c.band_pass.clone()
        self.filt = nn.Parameter(bp.view(n_filters, 1, -1), requires_grad=learn)
        self.k = bp.shape[-1]
        self.hop = int(SR * hop_ms / 1000)
        self.pool = pool
        self.out_dim = n_filters

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            y = torch.nn.functional.conv1d(x.float().unsqueeze(1), self.filt.float(), padding=self.k // 2).abs()
            if self.pool == "max":
                y = torch.nn.functional.max_pool1d(y, self.hop, self.hop)
            else:
                y = torch.nn.functional.avg_pool1d(y ** 2, self.hop, self.hop)
            y = torch.log(y + 1e-6)
        return y - y.mean(-1, keepdim=True)


class HighEnvelope(nn.Module):
    """F0-independent spectral ENVELOPE of the high band (default 2.5-8 kHz): the
    hypopharynx region that is hardest to move voluntarily. Cepstral smoothing (lifter keeps quefrencies below
    lifter_ms, i.e. removes harmonics of any F0 above ~1/lifter_ms Hz, so sung F0 does not leak in), then
    mel-spaced triangular pooling of the smoothed LOG envelope into n_bands. Pure DSP on the GPU, per utterance CMN."""

    def __init__(self, n_bands=64, f_min=2500.0, f_max=8000.0, win_ms=32, hop_ms=10, n_fft=1024, lifter_ms=0.75):
        super().__init__()
        self.spec = torchaudio.transforms.Spectrogram(n_fft=n_fft, win_length=int(SR * win_ms / 1000),
                                                      hop_length=int(SR * hop_ms / 1000), power=2,
                                                      window_fn=torch.hamming_window)
        self.n_fft, self.L = n_fft, max(2, int(SR * lifter_ms / 1000))
        fb = torchaudio.functional.melscale_fbanks(n_fft // 2 + 1, f_min, f_max, n_bands, SR)  # (bins, bands)
        self.register_buffer("fb", fb / fb.sum(0, keepdim=True).clamp_min(1e-8))
        self.out_dim = n_bands

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            ls = torch.log(self.spec(x.float()) + 1e-6)  # (B, bins, T)
            c = torch.fft.irfft(ls, n=self.n_fft, dim=1)  # real cepstrum
            c[:, self.L: self.n_fft - self.L + 1] = 0  # lifter: keep low quefrencies (symmetric)
            env = torch.fft.rfft(c, dim=1).real  # smoothed log envelope (B, bins, T)
            y = torch.einsum("bft,fk->bkt", env, self.fb)
        return y - y.mean(-1, keepdim=True)


class MultiStream(nn.Module):
    """Concatenate several front-ends along the feature axis (same 10 ms hop, centred frames), e.g. 80 log-mel + the
    65-bin 0-500 Hz / 128 ms F0 sub-band: one backbone sees timbre AND harmonic fine structure jointly instead
    of only meeting in late score fusion. Each stream keeps its own per-utterance CMN; frames trimmed to the shortest."""

    def __init__(self, streams):
        super().__init__()
        self.streams = nn.ModuleList([build_frontend(c) for c in streams])
        self.out_dim = sum(f.out_dim for f in self.streams)

    def forward(self, x):
        ys = [f(x) for f in self.streams]
        t = min(y.shape[-1] for y in ys)
        return torch.cat([y[..., :t] for y in ys], 1)


class ModSpec(nn.Module):
    """Spectro-temporal modulation spectrum .
    log-mel (n_mels) -> per band, |FFT| over a sliding window of win frames (10 ms hop) of the mean-removed trajectory ->
    log of modulation bins 1..n_mod (~1.6..25 Hz for win=64). Output (B, n_mels*n_mod, frames/hop)."""

    def __init__(self, n_mels=40, win=64, hop=2, n_mod=16):
        super().__init__()
        self.mel = LogMel(n_mels)
        self.win, self.hop, self.n_mod = win, hop, n_mod
        self.register_buffer("w", torch.hann_window(win), persistent=False)
        self.out_dim = n_mels * n_mod

    def forward(self, x):
        m = self.mel(x)  # (B, F, T), CMN already
        with torch.autocast("cuda", enabled=False):
            m = m.float()
            need = self.win + 16 * self.hop  # >= 17 output frames even for very short clips
            if m.shape[-1] < need:
                m = nn.functional.pad(m, (0, need - m.shape[-1]), mode="replicate")
            u = m.unfold(-1, self.win, self.hop)  # (B, F, T', win)
            u = (u - u.mean(-1, keepdim=True)) * self.w
            a = torch.log(torch.fft.rfft(u, dim=-1).abs()[..., 1:self.n_mod + 1] + 1e-4)  # (B, F, T', n_mod)
            b, f, t, k = a.shape
            return a.permute(0, 1, 3, 2).reshape(b, f * k, t)


class LPResidual(nn.Module):
    """Glottal-source view. Frame-wise LPC (order p, 20 ms Hann, 10 ms hop, autocorrelation +
    Levinson) inverse filter -> prediction residual (overlap-add) -> inner front-end (e.g. logmel/linspec) on the residual.
    Impersonators reshape the filter (formants) more readily than the source; the residual removes most of the envelope
    (Sreehari & Mary 2026: LP-residual source stream = strongest single cue for imitation detection)."""

    def __init__(self, inner, order=16, win=320, hop=160):
        super().__init__()
        self.inner = build_frontend(inner)
        self.p, self.win, self.hop = order, win, hop
        self.register_buffer("w", torch.hann_window(win, periodic=True), persistent=False)
        self.out_dim = self.inner.out_dim

    def residual(self, x):
        with torch.autocast("cuda", enabled=False):
            x = x.float()
            B, T = x.shape
            p, W, H = self.p, self.win, self.hop
            pad = (-(T - W)) % H if T > W else W - T
            xp = nn.functional.pad(x, (p, pad + W))
            fr = xp[:, p:].unfold(-1, W, H)                      # (B, N, W)
            hist = xp.unfold(-1, W + p, H)[:, : fr.shape[1]]     # (B, N, W+p) frame with p samples of history
            xw = fr * self.w
            r = torch.stack([(xw[..., k:] * xw[..., : W - k]).sum(-1) for k in range(p + 1)], -1)  # (B, N, p+1)
            r[..., 0] = r[..., 0] * (1 + 1e-4) + 1e-8
            a = torch.zeros(*r.shape[:-1], p + 1, device=x.device); a[..., 0] = 1
            err = r[..., 0].clone()
            for i in range(1, p + 1):  # Levinson-Durbin
                k = -(a[..., :i] * r[..., 1:i + 1].flip(-1)).sum(-1) / err
                a_prev = a.clone()
                a[..., 1:i + 1] = a_prev[..., 1:i + 1] + k.unsqueeze(-1) * a_prev[..., :i].flip(-1)
                err = err * (1 - k * k).clamp_min(1e-6)
            # e[n] = sum_k a_k x[n-k] over the frame (history gives x[n-k] for n<k)
            seg = hist.unfold(-1, p + 1, 1)[..., :W, :]          # (B, N, W, p+1) windows x[n-p..n]
            e = (seg * a.flip(-1).unsqueeze(-2)).sum(-1) * self.w  # (B, N, W)
            out = torch.zeros(B, xp.shape[1] - p, device=x.device)
            N = e.shape[1]
            idx = (torch.arange(N, device=x.device) * H).unsqueeze(-1) + torch.arange(W, device=x.device)
            out.scatter_add_(1, idx.reshape(1, -1).expand(B, -1), e.reshape(B, -1))
            out = out[:, :T]
            return out / (out.std(-1, keepdim=True) + 1e-5) * (x.std(-1, keepdim=True) + 1e-5)

    def forward(self, x):
        return self.inner(self.residual(x))


FRONTENDS = {"logmel": LogMel, "gammatone": LogGammatone, "linspec": LinearSpec, "lfcc": LFCC, "cqt": CQT, "sinc": SincBank, "multi": MultiStream, "highenv": HighEnvelope, "modspec": ModSpec, "lpres": LPResidual}


def build_frontend(cfg):
    cfg = dict(cfg)
    return FRONTENDS[cfg.pop("type")](**cfg)
