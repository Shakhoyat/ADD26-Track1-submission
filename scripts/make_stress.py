"""Stress copies of a labelled split (singing and channel proxies for validation).

There is no singing / unseen-condition data we may train or validate on, so we distort dev or train audio
with sources NEVER used in training (held-out third of MusicNet, see prepare_external.py) and with
content-preserving DSP manipulations (allowed by rule 4), then score every member on each copy (scoring only).

  python scripts/make_stress.py --split dev [--conds pitch_up4 pitch_dn4 sing codec music10 music5]

Output: data/cache/stress/<split>/audio_<cond>.{npy,csv}  (keys = original file_id)
                         data/manifests/stress/<split>_<cond>.csv              (same rows as the clean manifest)
Score with:  python scripts/score.py --ckpt ... --manifest data/manifests/stress/dev_sing.csv \
                 --bank data/cache/stress/dev/audio_sing --out ...
Deterministic: every file gets its own RNG seeded by (cond, file index).
"""
import argparse
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from add26.data.bank import Bank  # noqa: E402
from add26.data.dataset import AudioSource  # noqa: E402

SR = 16000
OUT = Path(os.environ.get("ADD26_STRESS_DIR", ROOT / "data/cache/stress"))
CACHE = ROOT / "data/cache"
CONDS = ["pitch_up4", "pitch_dn4", "sing", "psola", "world", "pvoc", "pvoc512", "pvoc_music10", "codec", "music10", "music5", "psing", "psing_m"]


def ffmpeg(x, af):
    cmd = ["ffmpeg", "-loglevel", "quiet", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", "-af", af,
           "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"]
    y = np.frombuffer(subprocess.run(cmd, input=x.astype(np.float32).tobytes(), capture_output=True,
                                     timeout=60).stdout, dtype=np.float32)
    return y.copy() if len(y) > len(x) // 4 else x


def pitch_af(cents):
    f = 2 ** (cents / 1200)
    return f"asetrate={SR * f:.3f},aresample={SR},atempo={1 / f:.6f}"


def conv(x, h, rms_match=True):
    h = h[np.argmax(np.abs(h)):]
    h = h / (np.linalg.norm(h) + 1e-9)
    y = signal.fftconvolve(x, h)[: len(x)]
    return y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9)) if rms_match else y


def codec(x, rng):
    enc, fmt, br = rng.choice([("libmp3lame", "mp3", "24k"), ("libopus", "ogg", "16k"), ("aac", "adts", "32k")])
    c = ["ffmpeg", "-loglevel", "quiet", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", "-c:a", enc,
         "-b:a", br, "-f", fmt, "pipe:1"]
    coded = subprocess.run(c, input=x.astype(np.float32).tobytes(), capture_output=True, timeout=60).stdout
    d = ["ffmpeg", "-loglevel", "quiet", "-i", "pipe:0", "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"]
    y = np.frombuffer(subprocess.run(d, input=coded, capture_output=True, timeout=60).stdout, dtype=np.float32)
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)].copy() if len(y) > len(x) // 2 else x


_banks = {}


def bank(name):
    if name not in _banks:
        _banks[name] = Bank(str(CACHE / name))
    return _banks[name]


def sing_pvoc(x, rng, max_st=5, n_fft=2048):
    """HELD-OUT pseudo-singing: STFT phase-vocoder (librosa, DSP only), never used as a training aug, so it is
    an unbiased check for members trained on PSOLA / WORLD / ffmpeg-sing. Sustain by phase-vocoder time stretch
    (1.1-1.5), then per note (0.15-0.6 s) a phase-vocoder pitch shift that moves the note's median YIN F0 to a scale
    degree within +-max_st semitones of the clip median (intra-note contour kept: "auto-tuned" speech), 30 ms crossfades.
    DO NOT add this to src/add26/data/augment.py."""
    import librosa
    from add26.data.augment import _SCALE
    try:
        y = librosa.effects.time_stretch(x, rate=1 / rng.uniform(1.1, 1.5), n_fft=n_fft)
        f0 = librosa.yin(y, fmin=70, fmax=600, sr=SR, frame_length=1024, hop_length=160)
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0]
        voiced = rms > 0.3 * np.median(rms)
        if voiced.sum() < 20:
            return x
        med = np.median(f0[voiced])
        deg = _SCALE[np.abs(_SCALE) <= max_st]
        out, xf, cur = np.zeros_like(y), int(0.015 * SR), 0
        win = np.ones(len(y))
        while cur < len(y):
            n = int(rng.uniform(0.15, 0.6) * SR)
            a, b = max(cur - xf, 0), min(cur + n + xf, len(y))
            seg = y[a:b]
            fr = slice(a // 160, max(b // 160, a // 160 + 1))
            v = voiced[fr]
            if v.sum() >= 3:
                st = 12 * np.log2(med * 2 ** (rng.choice(list(deg)) / 12) / np.median(f0[fr][v]))
                seg = librosa.effects.pitch_shift(seg, sr=SR, n_steps=float(np.clip(st, -9, 9)), n_fft=min(n_fft, 1024))[:b - a]
            w = np.ones(b - a)
            r = np.linspace(0, 1, min(2 * xf, b - a))
            if a > 0:
                w[:len(r)] = r
            if b < len(y):
                w[-len(r):] = r[::-1]
            out[a:b] += seg[:b - a] * w
            cur += n
        y = out * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(out ** 2)) + 1e-9))
    except Exception:
        return x
    return y.astype(np.float32) if len(y) > len(x) // 2 and np.isfinite(y).all() else x


def distort(x, cond, rng):
    if cond == "pitch_up4":
        return ffmpeg(x, pitch_af(400))
    if cond == "pitch_dn4":
        return ffmpeg(x, pitch_af(-400))
    if cond == "sing":  # crude speech-to-singing: slower (sustained), vibrato 5-6 Hz, raised pitch +2..+5 semitones
        return ffmpeg(x, f"atempo={rng.uniform(0.75, 0.85):.3f},vibrato=f={rng.uniform(5, 6):.2f}:d=0.25,"
                         + pitch_af(rng.uniform(200, 500)))
    if cond == "psola":  # note-quantised pseudo-singing, Praat PSOLA (same transform as the PSOLA training augmentation)
        from add26.data.augment import sing_psola
        return sing_psola(x, 5, rng)
    if cond == "world":  # note-quantised pseudo-singing, WORLD vocoder (same transform as the WORLD training augmentation)
        from add26.data.augment import sing_world
        return sing_world(x, 5, rng)
    if cond == "pvoc":
        return sing_pvoc(x, rng)
    if cond == "pvoc512":  # same, 32 ms phase-vocoder windows: much less transient smearing (closer to real singing)
        return sing_pvoc(x, rng, n_fft=512)
    if cond == "pvoc_music10":  # held-out singing + held-out MusicNet accompaniment at 10 dB SNR
        return distort(sing_pvoc(x, rng), "music10", rng)
    if cond in ("psing", "psing_m"):  # PSOLA singing proxy (vowel-only stretch, Saitou F0, 3 kHz)
        from add26.data.augment import praat_safe
        from add26.data.psing import psing_praat, psing_post
        seed = rng.randrange(2 ** 31)
        y = praat_safe(psing_praat, (x, seed), timeout=10.0)
        y = psing_post(x if y is None else y, seed)
        if cond == "psing_m":  # + held-out MusicNet accompaniment, vocal-to-accompaniment ratio ~ N(3, 2.5) dB
            b = bank("ext_music_mn_test")
            m = b.get(rng.randrange(len(b)))
            m = np.tile(m, len(y) // max(len(m), 1) + 1)
            s0 = rng.randrange(len(m) - len(y) + 1)
            m = m[s0:s0 + len(y)]
            lar = rng.gauss(3, 2.5)
            y = y + m * (np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(m ** 2)) + 1e-9) / 10 ** (lar / 20))
        return y
    if cond == "codec":
        return codec(x, rng)
    if cond.startswith("music"):
        b = bank("ext_music_mn_test")
        m = b.get(rng.randrange(len(b)))
        if len(m) < len(x):
            m = np.tile(m, len(x) // len(m) + 1)
        s = rng.randrange(len(m) - len(x) + 1)
        m = m[s:s + len(x)]
        snr = float(cond[5:])
        return x + m * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(m ** 2)) + 1e-9) / 10 ** (snr / 20))
    raise ValueError(cond)


def work(args):
    i, fid, x, cond = args
    rng = random.Random(f"{cond}:{i}")
    y = distort(np.asarray(x, dtype=np.float32), cond, rng)
    pk = np.abs(y).max()
    if pk > 0.99:
        y = y * (0.99 / pk)
    return (np.clip(y, -1, 1) * 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--conds", nargs="*", default=CONDS)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    man = pd.read_csv(ROOT / f"data/manifests/{a.split}.csv")
    src = AudioSource(CACHE)
    wavs = [src(r) for r in man.itertuples()]
    out = OUT / a.split
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "data/manifests/stress").mkdir(parents=True, exist_ok=True)
    for cond in a.conds:
        if "music" in cond and not (CACHE / "ext_music_mn_test.npy").exists():
            print("skip", cond, "(MusicNet bank not built yet)")
            continue
        with ProcessPoolExecutor(a.workers) as ex:
            arrs = list(ex.map(work, [(i, f, w, cond) for i, (f, w) in enumerate(zip(man.file_id, wavs))],
                               chunksize=16))
        lens = np.array([len(x) for x in arrs])
        np.save(out / f"audio_{cond}.npy", np.concatenate(arrs))
        pd.DataFrame({"key": man.file_id, "offset": np.concatenate([[0], np.cumsum(lens)[:-1]]), "length": lens}) \
            .to_csv(out / f"audio_{cond}.csv", index=False)
        m = man.copy()
        m["duration"] = lens / SR
        m["path"] = "stress:" + cond  # audio only from the stress bank (score.py --cache)
        m.to_csv(ROOT / f"data/manifests/stress/{a.split}_{cond}.csv", index=False)
        print(cond, len(m), "files, mean dur", round(m.duration.mean(), 2), "s (clean", round(man.duration.mean(), 2), ")")


if __name__ == "__main__":
    main()
