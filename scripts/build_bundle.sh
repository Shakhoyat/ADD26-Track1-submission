#!/bin/bash
# Build the supervised-ensemble scores from a spec: build_final -> make_submission on original and separated eval
# audio -> combine_gate delta 0.75.
# The duration term (beta 0.4) is applied afterwards with scripts/apply_edur.py.   usage: build_bundle.sh systems/<spec>.yaml NAME
cd "$(dirname "$0")/.."
SPEC=$1; N=$2; D=submissions/t1/bundle/$N; SB=${SEP_BANK:-data/cache/audio_eval_sep}; C=systems/eval/cache
mkdir -p $D; echo "bundle $N"
.venv/bin/python scripts/build_final.py --spec $SPEC --out-members $D/final_members.yaml --out-fusion $D/fusion.json 2>&1 | grep -v Warn | tail -4
.venv/bin/python scripts/make_submission.py --final $D/final_members.yaml --fusion $D/fusion.json --manifest data/manifests/eval.csv --out $D/orig --cache $C 2>&1 | grep -v Warn | tail -2
ADD26_AUDIO_BANKS=$SB .venv/bin/python scripts/make_submission.py --final $D/final_members.yaml --fusion $D/fusion.json --manifest data/manifests/eval_sep.csv --out $D/sep --cache $C 2>&1 | grep -v Warn | tail -2
.venv/bin/python scripts/combine_gate.py --orig $D/orig/submission.zip --sep $D/sep/submission.zip --delta 0.75 --out $D/gated_d075.zip
md5sum $D/gated_d075.zip
