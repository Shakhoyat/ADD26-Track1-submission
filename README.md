# TailorTorch: ADD 2026 Track 1 system (inference)

Inference code of our system for ADD 2026 Track 1 (audio impersonation detection). The method is described in
`../system_description/TailorTorch-Track1-system_description.pdf`. Every component was trained from scratch on the
Track 1 data; no pretrained model and no external speech is used.

## Checkpoints
The 288 network checkpoints and the vocal separator (about 7 GB) are not in this repository. Put them in `checkpoints/`
(or pass `--checkpoints <folder>`); `checkpoints.csv` lists every file name with its size and SHA-256. The GBM, the
singing gate and all fusion constants are small and included in `system/`.

## Install
```
pip install -r requirements.txt
```
Linux and a CUDA GPU are required (the networks score in bfloat16 on GPU; we used 12 GB cards). Python 3.12.

## Run
```
python infer.py --audio-dir <folder with .wav files> --out prediction.csv
```
- Input: 16 kHz wav files, searched recursively; `file_id` = file name without `.wav`.
- Output: `file_id,score`, higher = bona fide.
- `--work-dir` keeps intermediate results (default `<out folder>/work_<out name>`); an interrupted run continues where
  it stopped. `--workers` sets the CPU processes for the feature step.

## What it does
Each clip is scored on its own; no statistic is computed across the input clips.
1. Vocal separation (`separator.py`).
2. Per-clip signal-processing features (`dsp/`): Praat pitch and formant tracks, singing-gate descriptors, openSMILE
   eGeMAPS and ComParE functionals, voice-quality and frame statistics.
3. Singing gate g (`system/singing_gate.json`, logistic regression) and GBM score (`system/gbm/`).
4. 288 networks (`add26/`): 252 supervised detectors (ECAPA-TDNN on several front-ends, AASIST) on the original and on
   the separated audio, 24 MAE Conformers on the original audio, 12 MAE-Sing Conformers on the separated audio.
5. Fusion with the fixed constants in `system/constants.json` (member weights, dev statistics, α, δ = 0.75, β = 0.4):
   `F = 0.55 z_sup + 0.45 z_MAE`, `F_v = 0.8 z_sup(separated) + 0.2 z_Sing`,
   `S = (1 − g) F + g F_v − δ g + β g (ln d − 1)`, score = σ(S/4), d = clip duration in seconds.

## Layout
| Path | Content |
|---|---|
| `infer.py` | inference pipeline (separation, features, gate, GBM, 288 networks, fusion) |
| `src/add26/` | networks, front-ends, augmentation, synthetic singing, data loading, scoring |
| `scripts/` | data preparation, training, separator, features, gate, ensemble and final fusion |
| `configs/` | one training config per network type; `supervised_spec.yaml` = runs of the supervised ensemble |
| `system/` | GBM, gate, fusion constants |
| `checkpoints.csv` | expected checkpoint files |
| `third_party/` | licences of the AASIST and RawBoost code |

## Training
Run from this folder; scripts write `data/`, `experiments/`, `systems/` here. External non-speech audio (MUSAN noise/music,
RIRs, MusicNet) is read from `$ADD26_EXTERNAL` (default `external/`).
```
python scripts/build_manifest.py --root <Track 1 data folder>      # train/dev file lists
python scripts/cache_audio.py                                       # packed audio banks
python scripts/prepare_external.py --only noise|rir|h2              # non-speech augmentation banks
python scripts/build_psing_bank.py                                  # synthetic-singing copies of training clips
python scripts/train.py --config configs/h5_c8c2_pitch_codec.yaml --seed 0              # one supervised network (train -> dev)
python scripts/pretrain_mae_conformer.py --train data/manifests/traindev.csv --epochs 100 --crop-sec 2.0 --out experiments/mae_lf
python scripts/train.py --config configs/ssl2_conformer2d_lin_ft.yaml --init experiments/mae_lf/mae_backbone.pt
python scripts/train_sep.py --out experiments/sep/sep3.pt                                # vocal separator
```
Final networks are trained on train+dev (`--train data/manifests/traindev.csv`, train rows followed by dev rows) and
the last-epoch checkpoint is used. The gate is fitted with `scripts/g2_build.py`, the GBM with
`scripts/handcrafted_member.py`, the supervised ensemble is assembled with `scripts/build_final.py` /
`build_bundle.sh`, and the final scores with `scripts/build_submission.py`.

## Reproducibility
On evaluation clips, every intermediate result equals the one of our submitted run (separated audio, features, gate,
GBM). Network scores can differ by small bfloat16 steps when clips are scored in different batches; scoring the full
evaluation set in sorted file order reproduces them exactly.
