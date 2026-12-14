"""Build train/dev manifests (path, label, duration, sr, channels, rms, md5) from the read-only raw data."""
import argparse, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf

def info(path):
    d, sr = sf.read(path, dtype="float32", always_2d=True)
    m = d.mean(1)
    return dict(sr=sr, channels=d.shape[1], n_samples=len(m), duration=len(m) / sr,
                rms_db=float(20 * np.log10(np.sqrt((m**2).mean()) + 1e-9)),
                peak=float(np.abs(m).max()), subtype=sf.info(path).subtype,
                md5=hashlib.md5(Path(path).read_bytes()).hexdigest())

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/raw/track1_training_datasets")
ap.add_argument("--out", default="data/manifests")
a = ap.parse_args()
root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
for split in ["train", "dev"]:
    lab = pd.read_csv(root / "labels" / f"{split}_labels.csv")
    lab["path"] = [str((root / split / f"{f}.wav").resolve()) for f in lab.file_id]
    lab["target"] = (lab.label == "genuine").astype(int)  # 1 = bona fide (high score = genuine)
    with ThreadPoolExecutor(16) as ex:
        meta = pd.DataFrame(list(ex.map(info, lab.path)))
    df = pd.concat([lab, meta], axis=1); df["split"] = split
    df.to_csv(out / f"{split}.csv", index=False)
    print(split, len(df), "files on disk:", len(list((root / split).glob("*.wav"))))
