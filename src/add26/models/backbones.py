"""Spectrogram back-ends trained from scratch: LCNN, ResNet(18/34)+ASP, ECAPA-TDNN.

All take (B, F, T) features and return (embedding, logits[B, 2]); logit index 1 = genuine.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- pooling
class AttentiveStatsPool(nn.Module):
    """Attentive statistics pooling over time. x: (B, C, T) -> (B, 2C)."""

    def __init__(self, c, hidden=128, global_context=True):
        super().__init__()
        self.gc = global_context
        cin = c * 3 if global_context else c
        self.att = nn.Sequential(nn.Conv1d(cin, hidden, 1), nn.ReLU(), nn.BatchNorm1d(hidden),
                                 nn.Tanh(), nn.Conv1d(hidden, c, 1))

    def forward(self, x):
        if self.gc:
            t = x.size(-1)
            m = x.mean(-1, keepdim=True).expand(-1, -1, t)
            s = x.std(-1, keepdim=True).clamp(min=1e-4).expand(-1, -1, t)
            h = torch.cat([x, m, s], 1)
        else:
            h = x
        w = torch.softmax(self.att(h), dim=-1)
        mu = (x * w).sum(-1)
        sg = ((x ** 2) * w).sum(-1).sub(mu ** 2).clamp(min=1e-4).sqrt()
        return torch.cat([mu, sg], 1)


# ---------------------------------------------------------------- LCNN (Wang & Yamagishi 2021 style)
class MFM(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, 1)
        return torch.max(a, b)


def _mfm_conv(cin, cout, k, s=1, p=0):
    return nn.Sequential(nn.Conv2d(cin, 2 * cout, k, s, p), MFM())


class LCNN(nn.Module):
    def __init__(self, in_dim, emb_dim=160, dropout=0.7, **_):
        super().__init__()
        self.body = nn.Sequential(
            _mfm_conv(1, 32, 5, 1, 2), nn.MaxPool2d(2, 2),
            _mfm_conv(32, 32, 1), nn.BatchNorm2d(32, affine=False), _mfm_conv(32, 48, 3, 1, 1),
            nn.MaxPool2d(2, 2), nn.BatchNorm2d(48, affine=False),
            _mfm_conv(48, 48, 1), nn.BatchNorm2d(48, affine=False), _mfm_conv(48, 64, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            _mfm_conv(64, 64, 1), nn.BatchNorm2d(64, affine=False), _mfm_conv(64, 32, 3, 1, 1),
            nn.BatchNorm2d(32, affine=False),
            _mfm_conv(32, 32, 1), nn.BatchNorm2d(32, affine=False), _mfm_conv(32, 32, 3, 1, 1),
            nn.MaxPool2d(2, 2), nn.Dropout(dropout))
        f_out = in_dim // 16
        self.lstm = nn.LSTM(32 * f_out, emb_dim // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(emb_dim, 2)

    def forward(self, x):  # (B, F, T)
        h = self.body(x.unsqueeze(1))  # (B, C, F', T')
        b, c, f, t = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, t, c * f)
        o, _ = self.lstm(h)
        emb = o.mean(1)
        return emb, self.fc(emb)


# ---------------------------------------------------------------- ResNet + ASP (speaker-recipe)
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = nn.Sequential()
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(out)) + self.sc(x))


class ResNetASP(nn.Module):
    LAYERS = {"resnet18": [2, 2, 2, 2], "resnet34": [3, 4, 6, 3]}

    def __init__(self, in_dim, depth="resnet34", base=32, emb_dim=256, dropout=0.0, **_):
        super().__init__()
        layers = self.LAYERS[depth]
        self.stem = nn.Sequential(nn.Conv2d(1, base, 3, 1, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU())
        chans, blocks, cin = [base, base * 2, base * 4, base * 8], [], base
        for i, (c, n) in enumerate(zip(chans, layers)):
            for j in range(n):
                blocks.append(BasicBlock(cin, c, stride=(2 if (i > 0 and j == 0) else 1)))
                cin = c
        self.blocks = nn.Sequential(*blocks)
        f_out = (in_dim + 7) // 8
        self.pool = AttentiveStatsPool(cin * f_out)
        self.emb = nn.Sequential(nn.Linear(2 * cin * f_out, emb_dim), nn.BatchNorm1d(emb_dim))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, 2)

    def forward(self, x):
        h = self.blocks(self.stem(x.unsqueeze(1)))  # (B, C, F', T')
        h = h.flatten(1, 2)
        e = self.emb(self.pool(h))
        return e, self.fc(self.drop(F.relu(e)))


# ---------------------------------------------------------------- ECAPA-TDNN (Desplanques 2020)
class SEBlock(nn.Module):
    def __init__(self, c, r=128):
        super().__init__()
        self.se = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(c, r, 1), nn.ReLU(), nn.Conv1d(r, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.se(x)


class Res2Conv(nn.Module):
    def __init__(self, c, k, d, scale=8):
        super().__init__()
        self.scale, w = scale, c // scale
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv1d(w, w, k, dilation=d, padding=d * (k // 2)),
                                                  nn.ReLU(), nn.BatchNorm1d(w)) for _ in range(scale - 1)])

    def forward(self, x):
        xs, out, y = x.chunk(self.scale, 1), [], None
        for i, xi in enumerate(xs):
            if i == 0:
                y = xi
            else:
                y = self.convs[i - 1](xi + (y if i > 1 else 0))
            out.append(y)
        return torch.cat(out, 1)


class SERes2Block(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, c, 1), nn.ReLU(), nn.BatchNorm1d(c), Res2Conv(c, k, d),
                                 nn.Conv1d(c, c, 1), nn.ReLU(), nn.BatchNorm1d(c), SEBlock(c))

    def forward(self, x):
        return x + self.net(x)


class ECAPA(nn.Module):
    def __init__(self, in_dim, channels=512, emb_dim=192, dropout=0.0, **_):
        super().__init__()
        c = channels
        self.l1 = nn.Sequential(nn.Conv1d(in_dim, c, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(c))
        self.l2, self.l3, self.l4 = SERes2Block(c, 3, 2), SERes2Block(c, 3, 3), SERes2Block(c, 3, 4)
        self.mfa = nn.Sequential(nn.Conv1d(3 * c, 3 * c, 1), nn.ReLU())
        self.pool = AttentiveStatsPool(3 * c)
        self.emb = nn.Sequential(nn.BatchNorm1d(6 * c), nn.Linear(6 * c, emb_dim), nn.BatchNorm1d(emb_dim))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, 2)
        self.frame_dim = 3 * c

    def forward(self, x):
        h1 = self.l1(x)
        h2 = self.l2(h1)
        h3 = self.l3(h2)
        h4 = self.l4(h3)
        m = self.mfa(torch.cat([h2, h3, h4], 1))
        self.frames = m  # (B, 3C, T) frame-level features, read by the optional frame-level aux head (train.py)
        e = self.emb(self.pool(m))
        return e, self.fc(self.drop(F.relu(e)))


class ConformerBlock(nn.Module):
    """Macaron Conformer block (Gulati et al. 2020): Half-FFN -> MHSA -> Depthwise Conv -> Half-FFN -> LayerNorm."""

    def __init__(self, dim=256, heads=4, kernel_size=15, dropout=0.15):
        super().__init__()
        self.ff1 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(dim * 2, dim), nn.Dropout(dropout))
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.drop_attn = nn.Dropout(dropout)
        self.norm_conv = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, 1)
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.bn = nn.BatchNorm1d(dim)
        self.pw2 = nn.Conv1d(dim, dim, 1)
        self.drop_conv = nn.Dropout(dropout)
        self.ff2 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(dim * 2, dim), nn.Dropout(dropout))
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x):  # (B, T, D)
        x = x + 0.5 * self.ff1(x)
        h = self.norm_attn(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop_attn(h)
        h = self.norm_conv(x).transpose(1, 2)  # (B, D, T)
        h = F.glu(self.pw1(h), dim=1)
        h = self.drop_conv(self.pw2(F.silu(self.bn(self.dw(h))))).transpose(1, 2)
        x = x + h
        x = x + 0.5 * self.ff2(x)
        return self.norm_out(x)


class Conformer2D(nn.Module):
    """From-scratch 2D-Conv Subsampling Stem + Macaron Conformer + Attentive Statistics Pooling.
    Genuinely non-ECAPA architecture capturing 2D spectro-temporal harmonic/vibrato patterns and global temporal context."""

    def __init__(self, in_dim, dim=256, layers=4, heads=4, kernel_size=15, emb_dim=192, dropout=0.3,
                 mfa_layers=False, drift_pool=False, **_):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=(2, 1), padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
        )
        f_out = (in_dim + 3) // 4
        # Verify exact output frequency dim for arbitrary in_dim
        with torch.no_grad():
            f_out = self.stem(torch.zeros(1, 1, in_dim, 32)).shape[2]
        self.proj = nn.Sequential(nn.Linear(64 * f_out, dim), nn.LayerNorm(dim), nn.Dropout(0.15))
        self.blocks = nn.ModuleList([ConformerBlock(dim, heads, kernel_size, dropout=0.15) for _ in range(layers)])
        self.mfa_layers = mfa_layers
        self.drift_pool = drift_pool
        if mfa_layers:
            self.layer_weights = nn.Parameter(torch.zeros(layers))
        self.pool = AttentiveStatsPool(dim)
        p_dim = 3 * dim if drift_pool else 2 * dim
        self.emb = nn.Sequential(nn.BatchNorm1d(p_dim), nn.Linear(p_dim, emb_dim), nn.BatchNorm1d(emb_dim))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, 2)
        self.frame_dim = dim

    def forward_features(self, x):  # (B, F, T) -> list of (B, T', D) per layer
        h = self.stem(x.unsqueeze(1))  # (B, 64, F', T')
        b, c, f, t = h.shape
        h = self.proj(h.permute(0, 3, 1, 2).reshape(b, t, c * f))  # (B, T', D)
        outs = []
        for blk in self.blocks:
            h = blk(h)
            outs.append(h)
        return outs

    def forward(self, x):  # (B, F, T)
        outs = self.forward_features(x)
        if self.mfa_layers:
            w = F.softmax(self.layer_weights, dim=0)
            h = sum(w[i] * outs[i] for i in range(len(outs)))
        else:
            h = outs[-1]
        m = h.transpose(1, 2)  # (B, D, T')
        self.frames = m
        pooled = self.pool(m)
        if self.drift_pool:
            half = m.shape[-1] // 2
            drift = (m[:, :, :half].mean(-1) - m[:, :, half:].mean(-1)).abs() if half >= 1 else m.new_zeros(m.shape[0], m.shape[1])
            pooled = torch.cat([pooled, drift], dim=1)
        e = self.emb(pooled)
        return e, self.fc(self.drop(F.relu(e)))


class RawWaveConformer(nn.Module):
    """100% from-scratch Raw-Waveform 7-layer 1D Conv Encoder (20 ms hop) + Macaron Conformer-MFA + Attentive Stats/Drift Pool.
    Pretrainable with masked discrete-unit prediction (HuBERT-style on Track 1 audio only) to capture raw phase and
    mid-layer phonetic/articulatory cues missed by magnitude spectrograms."""

    def __init__(self, dim=256, layers=6, heads=4, kernel_size=15, emb_dim=192, dropout=0.4,
                 mfa_layers=True, drift_pool=True, **_):
        super().__init__()
        spec = [(1, dim, 10, 5), (dim, dim, 3, 2), (dim, dim, 3, 2), (dim, dim, 3, 2),
                (dim, dim, 3, 2), (dim, dim, 2, 2), (dim, dim, 2, 2)]  # total stride = 320 samples (20 ms @ 16 kHz)
        self.conv_enc = nn.Sequential(*[
            nn.Sequential(nn.Conv1d(ci, co, k, stride=s, padding=k // 2, bias=False), nn.GroupNorm(1, co), nn.GELU())
            for ci, co, k, s in spec
        ])
        self.feat_norm = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.15))
        self.blocks = nn.ModuleList([ConformerBlock(dim, heads, kernel_size, dropout=0.15) for _ in range(layers)])
        self.mfa_layers = mfa_layers
        self.drift_pool = drift_pool
        if mfa_layers:
            self.layer_weights = nn.Parameter(torch.zeros(layers))
        self.pool = AttentiveStatsPool(dim)
        p_dim = 3 * dim if drift_pool else 2 * dim
        self.emb = nn.Sequential(nn.BatchNorm1d(p_dim), nn.Linear(p_dim, emb_dim), nn.BatchNorm1d(emb_dim))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, 2)
        self.frame_dim = dim

    def encode_wav(self, wav):  # (B, T) -> (B, T', D)
        h = self.conv_enc(wav.unsqueeze(1)).transpose(1, 2)
        return self.feat_norm(h)

    def forward_from_latents(self, h):  # (B, T', D) -> list of (B, T', D) per layer
        outs = []
        for blk in self.blocks:
            h = blk(h)
            outs.append(h)
        return outs

    def forward(self, wav):  # (B, T)
        outs = self.forward_from_latents(self.encode_wav(wav))
        if self.mfa_layers:
            w = F.softmax(self.layer_weights, dim=0)
            h = sum(w[i] * outs[i] for i in range(len(outs)))
        else:
            h = outs[-1]
        m = h.transpose(1, 2)
        self.frames = m
        pooled = self.pool(m)
        if self.drift_pool:
            half = m.shape[-1] // 2
            drift = (m[:, :, :half].mean(-1) - m[:, :, half:].mean(-1)).abs() if half >= 1 else m.new_zeros(m.shape[0], m.shape[1])
            pooled = torch.cat([pooled, drift], dim=1)
        e = self.emb(pooled)
        return e, self.fc(self.drop(F.relu(e)))


BACKBONES = {"lcnn": LCNN, "resnet": ResNetASP, "ecapa": ECAPA, "conformer2d": Conformer2D}
