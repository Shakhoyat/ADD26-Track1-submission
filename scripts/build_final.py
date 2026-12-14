"""Freeze the final system: final_members.yaml (final train+dev checkpoints) + fusion.json (weights, dev z-stats).
Spec keys: p1 = development runs (train -> dev), p2 = reverse runs (dev -> train), f3 = final runs (train+dev).

  python scripts/build_final.py --spec systems/final_spec.yaml --out-members systems/final_members.yaml \
      --out-fusion systems/fusion.json

final_spec.yaml: {member: {weight: k, p1: [...], f3: [...], p2: [...] (optional)}}  (or eval_scores: csv instead of f3,
for hand-crafted members fitted on train+dev by their own script); list items:
  "note: <prefix>"   latest finished experiment whose note starts with prefix
  "notes: <prefix>"  ALL finished experiments with such a note (one per distinct note, latest) -> new seeds join
  <path>             a scores csv (p1/p2) or checkpoint (f3)
- z-stats (mu, sd) per member = statistics of the seed-averaged dev (p1) scores (val_last.csv: the checkpoint's own eval
  mode, which make_submission reproduces by not overriding --mode). Eval is z-normed with these frozen constants.
- Prints the dev EER of the fused p1 scores with exactly these weights/stats.
Notes resolve to the latest FINISHED experiment whose NOTES.md note starts with the prefix.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from add26.eval.metrics import compute_eer  # noqa: E402

EXPS = sorted((ROOT / "experiments").glob("v*/NOTES.md"), key=lambda p: int(p.parent.name[1:]))


def resolve(item, need):
    """list item -> [experiment dir or path] (see module doc)."""
    if item.startswith("notes:"):
        pre, by_note = item[6:].strip(), {}
        for d in EXPS:
            if not ((d.parent / need).exists() and (d.parent / "summary.json").exists()):  # finished runs only
                continue
            for ln in d.read_text().splitlines():
                if ln.startswith(f"- note: {pre}"):
                    by_note[ln] = d.parent  # EXPS is sorted -> latest wins
                    break
        return sorted(by_note.values(), key=lambda p: int(p.name[1:]))
    if not item.startswith("note:"):
        return [ROOT / item]
    pre = item[5:].strip()
    hits = [d.parent for d in EXPS if f"- note: {pre}" in d.read_text() and (d.parent / need).exists()
            and (d.parent / "summary.json").exists()]
    assert hits, f"no finished experiment with note '{pre}'"
    return [hits[-1]]


def _paths(items, need):
    out = [p for i in items for p in resolve(i, need)]
    assert out, f"nothing finished for {items}"
    return [p / need if p.is_dir() else p for p in out]


def _fused_eer(lists, w, verbose=False, part="P1", clip=None):
    """seed-averaged z-normed weighted mean of val_last scores -> (EER, mu, sd, used experiments)."""
    Z, mu, sd, used, y = {}, {}, {}, {}, None
    for m, paths in lists.items():
        dfs = [pd.read_csv(p).set_index("file_id") for p in paths]
        y = dfs[0].target if y is None else y
        sc = pd.concat([d.score for d in dfs], axis=1).mean(axis=1).reindex(y.index)
        assert sc.notna().all(), f"{m}: {part} scores do not cover the val set"
        mu[m], sd[m] = float(sc.mean()), float(sc.std())
        Z[m] = (sc - mu[m]) / sd[m]
        if clip and clip.get(m):  # clip member z-scores (tails dominate the mean under shift)
            Z[m] = Z[m].clip(-clip[m], clip[m])
        used[m] = [p.parents[1].name for p in paths]
        if verbose:
            print(f"  {part} {m:12s} w{w[m]:g} {used[m]} EER {compute_eer(y, sc)[0]:.2f}")
    fused = sum(Z[m] * w[m] for m in w) / sum(w.values())
    return compute_eer(y, fused)[0], mu, sd, used


def build(spec, spec_name="", verbose=False):
    """spec dict -> (final_members, fusion, info). info: p1_eer, p2_eer (None if any member lacks P2), experiments."""
    w = {m: float(s.get("weight", 1)) for m, s in spec.items()}
    p1 = {m: _paths(s["p1"], "scores/val_last.csv") for m, s in spec.items()}
    clip = {m: float(s["clip"]) for m, s in spec.items() if s.get("clip")}
    p1_eer, mu, sd, used = _fused_eer(p1, w, verbose, clip=clip)
    final, f3_used = {}, {}
    for m, s in spec.items():
        if s.get("eval_scores"):  # non-network member (hand-crafted GBM/LR): fitted on train+dev, eval scores precomputed
            final[m] = {"scores": s["eval_scores"]}
            f3_used[m] = [s["eval_scores"]]
            continue
        f3 = _paths(s["f3"], "checkpoints/last.pt")
        final[m] = {"ckpts": [str(p.relative_to(ROOT)) for p in f3]}
        f3_used[m] = [p.parents[1].name for p in f3]
        if verbose:
            print(f"  F3 {m:12s} {f3_used[m]}")
    p2_eer, p2_used = None, None
    try:
        if all(s.get("p2") for s in spec.values()):
            p2_eer, _, _, p2_used = _fused_eer({m: _paths(s["p2"], "scores/val_last.csv") for m, s in spec.items()},
                                               w, verbose, "P2", clip=clip)
    except AssertionError as e:
        print("P2 skipped:", e)
    fusion = dict(spec=spec_name, weights=w, method="mean", stats={"dev": {"mu": mu, "sd": sd}})
    if clip:
        fusion["clip"] = clip
    info = dict(p1_eer=round(p1_eer, 3), p2_eer=None if p2_eer is None else round(p2_eer, 3),
                p1_runs=used, p2_runs=p2_used, f3_runs=f3_used)
    return final, fusion, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out-members", required=True)
    ap.add_argument("--out-fusion", required=True)
    a = ap.parse_args()
    final, fusion, info = build(yaml.safe_load(open(ROOT / a.spec)), a.spec, verbose=True)
    print(f"fused dev EER (these weights / stats): {info['p1_eer']:.2f}"
          + (f" | fused reverse: {info['p2_eer']:.2f}" if info["p2_eer"] is not None else ""))
    yaml.safe_dump(final, open(ROOT / a.out_members, "w"), sort_keys=False)
    json.dump(fusion, open(ROOT / a.out_fusion, "w"), indent=2)
    print("wrote", a.out_members, a.out_fusion)


if __name__ == "__main__":
    main()
