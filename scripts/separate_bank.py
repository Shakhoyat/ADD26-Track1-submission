"""Apply the from-scratch accompaniment-suppression model (scripts/train_sep.py) to an audio bank, file by file.
Writes an int16 bank (<out>.npy + <out>.csv: key,offset,length) and, for dev stress conditions, a manifest copy.
  python scripts/separate_bank.py --ckpt experiments/sep/sep1.pt --src data/cache/stress/dev/audio_psing_m \
      --out data/cache/stress/dev/audio_psing_m_sep --manifest-from data/manifests/stress/dev_psing_m.csv \
      --manifest-out data/manifests/stress/dev_psing_m_sep.csv
Per-file: peak-safe, same length as input; no cross-file statistics.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_sep import load_sep, separate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--manifest-from"); ap.add_argument("--manifest-out")
ap.add_argument("--keys", help="optional CSV with a file_id column: only these keys")
a = ap.parse_args()
torch.backends.cudnn.benchmark = False  # variable lengths: avoid per-shape workspace growth 
model = load_sep(a.ckpt).eval()
idx = pd.read_csv(f"{a.src}.csv")
if a.keys:
    keep = set(pd.read_csv(a.keys).file_id); idx = idx[idx.key.isin(keep)].reset_index(drop=True)
mm = np.load(f"{a.src}.npy", mmap_mode="r")
outs, lens = [], []
with torch.no_grad():
    for i, (o, n) in enumerate(zip(idx.offset, idx.length)):
        x = torch.from_numpy(np.asarray(mm[o:o + n], dtype=np.float32) / 32768.0).cuda()[None]
        pad = (-x.shape[-1]) % 16000 + 512  # bucket to whole seconds -> few distinct shapes
        y = separate(model, torch.nn.functional.pad(x, (0, pad)))[0, :n]
        y = y.clamp(-1, 1).mul(32767).round().short().cpu().numpy()
        outs.append(y); lens.append(n)
        if i % 500 == 0:
            torch.cuda.empty_cache()
        if i % 2000 == 0:
            print(i, len(idx), flush=True)
lens = np.array(lens); offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.save(f"{a.out}.npy", np.concatenate(outs))
pd.DataFrame({"key": idx.key, "offset": offs, "length": lens}).to_csv(f"{a.out}.csv", index=False)
if a.manifest_from:
    m = pd.read_csv(ROOT / a.manifest_from)
    m["path"] = "stress:" + Path(a.out).name.removeprefix("audio_")
    m.to_csv(ROOT / a.manifest_out, index=False)
print("wrote", a.out, len(idx))
