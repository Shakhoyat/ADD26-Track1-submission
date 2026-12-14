"""Precompute PSOLA singing-proxy copies (src/add26/data/psing.py) of every train+dev utterance -> K packed banks
data/cache/psing_k{k}.npy/.csv (key = file_id). Live Praat in DataLoader workers makes training CPU-bound;
the Augmenter now samples one of the K cached copies with prob psing_p (aug: {psing_bank: data/cache/psing, psing_p}).
Seeds differ from the dev stress copies (make_stress uses its own per-file seed); failures/timeouts keep the original."""
import sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from add26.data.dataset import AudioSource  # noqa
from add26.data.augment import praat_safe  # noqa
from add26.data.psing import psing_praat, psing_post  # noqa
K = 4
SRC = None


def work(args):
    global SRC
    fid, path, k = args
    if SRC is None:
        SRC = AudioSource(ROOT / "data/cache")
    x = SRC(pd.Series({"file_id": fid, "path": path}))
    seed = (zlib.crc32(fid.encode()) * 7 + 1009 * (k + 1)) % (2 ** 31)
    y = praat_safe(psing_praat, (x, seed), 10.0)
    if y is None:
        return fid, k, x, 0
    y = psing_post(y, seed, crop=None)
    y = y * (np.sqrt(np.mean(x ** 2) + 1e-12) / np.sqrt(np.mean(y ** 2) + 1e-12))
    return fid, k, np.clip(y, -1, 1), 1


if __name__ == "__main__":
    man = pd.read_csv(ROOT / "data/manifests/traindev.csv")
    keys = list(man.file_id)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as p:
        for k in range(K):
            out, ok = {}, 0
            jobs = [(r.file_id, r.path, k) for r in man.itertuples()]
            for i, (fid, _, y, s) in enumerate(p.imap_unordered(work, jobs, chunksize=8)):
                out[fid] = (y * 32767).astype(np.int16)
                ok += s
                if i % 2000 == 0:
                    print(k, i, len(jobs), "ok", ok, flush=True)
            arrs = [out[f] for f in keys]
            lens = np.array([len(a) for a in arrs])
            np.save(ROOT / f"data/cache/psing_k{k}.npy", np.concatenate(arrs))
            pd.DataFrame({"key": keys, "offset": np.r_[0, np.cumsum(lens)[:-1]], "length": lens}).to_csv(
                ROOT / f"data/cache/psing_k{k}.csv", index=False)
            print("bank", k, "done", ok, "/", len(jobs), "transformed", flush=True)
            del out, arrs
