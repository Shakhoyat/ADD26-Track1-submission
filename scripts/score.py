"""Score a manifest with a trained checkpoint (multi-crop). Output CSV: file_id,score[,target].

  python scripts/score.py --ckpt experiments/v3/checkpoints/last.pt --manifest data/manifests/dev.csv \
      --out experiments/v3/scores/dev_last.csv
For evaluation data, the manifest only needs file_id,path (no labels).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from add26.data.dataset import SR, AudioSource, EvalSet  # noqa: E402
from add26.eval.metrics import compute_eer  # noqa: E402
from add26.models import build_model  # noqa: E402
from add26.train_utils import score_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mode", choices=["full", "crop"], help="override the checkpoint's scoring mode")
ap.add_argument("--min-sec", type=float, default=1.0, help="with --mode full: repeat-pad clips shorter than this")
ap.add_argument("--bank", nargs="*", help="read audio ONLY from these bank prefixes (stress copies), not data/cache")
ap.add_argument("--frames", nargs="*", default=[], help="frame-track bank prefixes (side-channel models), e.g. data/features/frames/eval")
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
cfg = st["cfg"]
if a.mode:
    cfg["eval"] = {"mode": a.mode, "max_sec": 10.0, "min_sec": a.min_sec} if a.mode == "full" else {}
model = build_model(cfg).to(dev)
model.load_state_dict({k.removeprefix("module."): v for k, v in st["model"].items() if k != "n_averaged"})
ROOT = Path(__file__).resolve().parents[1]
fb = None
if cfg.get("side"):
    from add26.data.dataset import FrameBank
    fb = FrameBank(a.frames or [ROOT / "data/features/frames" / s for s in ("train", "dev")])
ds = EvalSet(a.manifest, cfg["data"].get("loudness_norm", True), source=AudioSource(ROOT / "data/cache", prefixes=a.bank), frames=fb)
sc = score_cfg(model, ds, cfg, dev)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
sc.to_csv(a.out, index=False)
if (sc.target >= 0).all():
    print(f"EER: {compute_eer(sc.target, sc.score)[0]:.2f}%")
print("wrote", a.out)
