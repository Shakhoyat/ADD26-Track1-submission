"""openSMILE functionals (DSP feature extractor, no learned model): eGeMAPSv02 (88) and ComParE_2016 (6373).

  python scripts/extract_smile.py --split train      # manifest data/manifests/<split>.csv
Outputs data/features/smile/<split>_<set>.npy (float32) + <split>_<set>.csv (file_id order + column names in .cols)
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from add26.data.dataset import AudioSource  # noqa: E402
from add26.utils import ROOT  # noqa: E402

_st = {}


def work(row):
    import opensmile
    if not _st:
        _st["src"] = AudioSource(ROOT / "data/cache")
        _st["eg"] = opensmile.Smile(opensmile.FeatureSet.eGeMAPSv02, opensmile.FeatureLevel.Functionals)
        _st["cp"] = opensmile.Smile(opensmile.FeatureSet.ComParE_2016, opensmile.FeatureLevel.Functionals)
    x = _st["src"](row).astype(np.float32)
    if len(x) < 1600:
        x = np.tile(x, 1600 // max(len(x), 1) + 1)
    eg = _st["eg"].process_signal(x, 16000)
    cp = _st["cp"].process_signal(x, 16000)
    return eg.to_numpy()[0].astype(np.float32), cp.to_numpy()[0].astype(np.float32), list(eg.columns), list(cp.columns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / f"data/manifests/{a.split}.csv")
    od = ROOT / "data/features/smile"
    od.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(work, [r for _, r in df.iterrows()], chunksize=16))
    for i, name in ((0, "egemaps"), (1, "compare")):
        np.save(od / f"{a.split}_{name}.npy", np.stack([r[i] for r in res]))
        df[["file_id"]].to_csv(od / f"{a.split}_{name}.csv", index=False)
        (od / f"{name}.cols").write_text("\n".join(res[0][i + 2]))
    print(a.split, len(df), "done")


if __name__ == "__main__":
    main()
