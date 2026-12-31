# Terranova: onboard detection of small space debris

Terranova is a student project (Conrad Challenge) for a CubeSat camera payload that finds small, untracked debris on board
and sends down short alerts instead of raw images. This repository holds the detection model and everything used to train
and test it.

**Status, December 30, 2026:** a working prototype in Python, tested on real images from NEOSSat, a Canadian space
telescope. The final test on three locked days has not been run yet.

## How it works

1. **Calibrate.** Remove the camera's fixed pattern and the background.
2. **Subtract.** Take the previous frame away from the current one, so stars cancel and moving things stay.
3. **Find candidates (front end v5).** Filters pick out short bright spots and long faint streaks.
4. **Classify.** Three small neural networks (23,714 parameters each) score a 64 x 64 pixel cut-out of every candidate.
   An add-on then adjusts the score using the streak's length and brightness.
5. **Track.** An alert needs the object to line up in 3 frames.

Current setting: `ens_v5` + add-on, front end v5, score of at least 0.555, 3 frames to confirm.

## What is in each folder

| Folder | Contents |
|---|---|
| `model/` | **The current model.** `terranova_classifier.onnx` (network), `addon.json` (add-on and cutoff), `model_card.json` |
| `src/` | All Python code. It stays in one folder because the scripts import each other |
| `runs/` | Every trained network, including earlier versions and experiments that were not adopted |
| `lodo/` | Leave-one-day-out results: each day scored by a model that never saw it |
| `results/` | Other result files (`.json`, `.txt`) and `results/figures/` |
| `docs/` | Older guides and notes |

`model/` is a copy of the files in `runs/ens_v5/` and `runs/ens_v5_addon/`, so you can take that folder alone.

## Setup

Developed on a Mac with Python 3.13. Run every command from the main folder of this repository.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/quick_check.py
```

The last line needs no images. It loads the model, scores two made-up cut-outs and should end with `OK`.

## Try it in the browser

```
python src/terranova_studio.py --run runs/ens_v5 --front-end v5
```

Open http://127.0.0.1:8765. The Practice set works straight away, and you can upload your own night-sky photos. Several
photos in a row of the same view work better than one. The studio shows the network's score without the add-on, so it
starts with a cutoff of 0.35, not 0.555.

## Test it on real NEOSSat images

Days are written as year + day of the year, so 2026046 is February 15, 2026. The images are public and need no account.
They are stored next to this repository, in `../real_data/neossat/`.

```
python src/neossat_fetch.py --days 2026046 2026270 --out ../real_data/neossat

python src/addon.py eval runs/ens_v5_addon/addon_check.json \
    --dir ../real_data/neossat/2026046 --dir ../real_data/neossat/2026270 \
    --front-end v5 --onnx model/terranova_classifier.onnx \
    --p-grid 0,0.5551 --inject 3000 --repeat 2 --workers 6 --out results/my_validation.json
```

This adds simulated streaks to the real images and counts how many are found, plus the false tracks when nothing is
added. `addon_check.json` is the add-on fitted without these two days. For other days, use `model/addon.json`.

To test the network without the add-on, use `src/real_eval.py` with the same options, from `--dir` onwards.

**Do not use days 2026021, 2026067 or 2026248.** They are locked for one final test.

## Train it again

You need the training days as well: 2026001, 2026039, 2026040, 2026102 and 2026265. New names are used below so the
existing models are not overwritten.

```
R=../real_data/neossat
python src/neossat_fetch.py --days 2026001 2026039 2026040 2026102 2026265 --out $R

# 1. turn the images into training and validation backgrounds
python src/real_bank.py --dir $R/2026001 --dir $R/2026039 --dir $R/2026040 --dir $R/2026102 --dir $R/2026265 --out banks/train
python src/real_bank.py --dir $R/2026046 --dir $R/2026270 --out banks/val

# 2. train three networks, starting from the v4 ones
for s in 0 1 2; do
  python src/train.py --name my_v5_s$s --seed $s --front-end v5 --init runs/real_v4_s$s/model.pt \
      --steps 3000 --lr 3e-4 --real-bank banks/train --real-frac 0.5 --real-val banks/val
done

# 3. combine them into one model
python src/ensemble.py --runs runs/my_v5_s0 runs/my_v5_s1 runs/my_v5_s2 --out runs/my_ens_v5 \
    --calib data_cache/realval_val_3000_seed3003_line5.npz
```

The download script takes each day's longest run of frames, so day 2026001 may not match our original set exactly.

A retrained network needs its add-on and cutoff chosen again. That takes `src/lodo.py`, then `src/fusion_test.py`, then
`src/addon.py build`. The notes at the top of each file explain how to run it.

## Results so far

These are **simulated streaks added to real NEOSSat images**, measured per frame. SNR is brightness compared with noise.

| | Validation days (2) | Days the model never saw (6) |
|---|---|---|
| Faint streaks found, SNR 7-10 | 29% | 26% |
| Medium streaks found, SNR 10-20 | 78% | 69% |
| Bright streaks found, SNR 20 and up | 99% | 95% |
| False tracks, 3-frame confirmation | 0 in 56 frames | 1 in 183 frames |

- The validation column uses the cutoff 0.555, which was picked after seeing a table of results for these days. The other
  column comes from the leave-one-day-out models with a slightly looser cutoff, and leaves out the comet day described below.
- **First real object:** on day 2026040 the pipeline flagged the satellite STARLINK-36190, about 1,800 km away, using models
  that never saw that day. It was in one frame only, so it did not trigger an alert. It was the only one found out of 13
  catalogue crossings checked that day.

## Known limits

- **Long exposures.** On the one day with 120-second exposures (2026265, a comet) the model finds few streaks.
  Terranova's planned exposure is 0.1 seconds.
- **Tracking at 10 frames per second** has only been tested in simulation. NEOSSat takes frames many seconds apart.
- **Speed.** Front end v5 takes about 0.59 seconds per frame in this Python code. Running at 10 frames per second needs 0.1.
- **Real objects.** One clear detection is not enough to give a detection rate.

## What each script does

| Purpose | Scripts in `src/` |
|---|---|
| Detection pipeline | `terranova_reality_checks.py`, `terranova_tracking.py`, `frontend_v4.py`, `frontend_v5.py`, `addon.py` |
| Real images | `neossat_fetch.py`, `terranova_real.py`, `real_bank.py`, `external_data.py` |
| Training | `model.py`, `data.py`, `train.py`, `ensemble.py`, `hard_negatives.py` |
| Measuring accuracy | `real_eval.py`, `lodo.py`, `confusion_matrix.py`, `frontend_bench.py` |
| Real satellites | `neossat_satlabel.py`, `whereami.py`, `satcheck.py`, `slowtrack.py` |
| Review desk | `terranova_studio.py`, `studio_ui.html` |
| Diagnosis and experiments | `diagnose_days.py`, `diagnose_lodo.py`, `sweep_lodo.py`, `frame_check.py`, `scale_test.py`, `fusion_test.py`, `pilot_v6.py`, `v7.py` |

Notes inside the scripts say `python real_eval.py`. In this repository, write `python src/real_eval.py`.

## Not included

NEOSSat images, training backgrounds and cached cut-outs are left out because of their size; the scripts above download or
rebuild them. Satellite orbit files from Space-Track, the results made from them, and photos uploaded to the studio are
also left out.
