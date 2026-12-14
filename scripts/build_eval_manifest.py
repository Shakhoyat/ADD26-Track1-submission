"""Manifest for unlabeled evaluation audio (file_id, path, duration, sr, channels, rms_db), for score.py.

  python scripts/build_eval_manifest.py --wav-dir <eval wav folder> --out data/manifests/eval.csv
No labels are read or created; durations are only used by the duration term of Eq. (2).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


def info(path):
    d, sr = sf.read(path, dtype="float32", always_2d=True)
    m = d.mean(1)
    return dict(file_id=Path(path).stem, path=str(Path(path).resolve()), sr=sr, channels=d.shape[1],
                n_samples=len(m), duration=len(m) / sr, rms_db=float(20 * np.log10(np.sqrt((m ** 2).mean()) + 1e-9)))


ap = argparse.ArgumentParser()
ap.add_argument("--wav-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ext", default="wav")
a = ap.parse_args()
files = sorted(Path(a.wav_dir).rglob(f"*.{a.ext}"))
with ThreadPoolExecutor(16) as ex:
    df = pd.DataFrame(list(ex.map(info, files)))
assert df.file_id.is_unique, "duplicate file stems"
bad = df[df.sr != 16000]
if len(bad):
    print(f"WARNING: {len(bad)} files not at 16 kHz (load_wav asserts 16 kHz: resample them first)")
df.to_csv(a.out, index=False)
print(len(df), "files; duration mean", round(df.duration.mean(), 2), "s ->", a.out)
