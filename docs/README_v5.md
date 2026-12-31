# Terranova v5 kit (Dec 14, 2026)

Everything here goes in the `terranova_model` folder next to the existing scripts. Nothing is deleted.

| File | New / replaces | What it does |
|---|---|---|
| `frontend_v5.py` | new | Front end v5 ("line5"): v4 plus a sharp-pixel (cosmic-ray) mask before the line filters and noise measured per region instead of once per frame |
| `frontend_bench.py` | new | v3 / v4 / v5 candidate-stage comparison on NEOSSat-like synthetic pairs (no real data needed) |
| `hard_negatives.py` | new | Mines the artefacts the current classifier gets wrong from TRAINING banks |
| `train.py` | replaces | Adds `--front-end v5`, `--hard-neg` / `--hard-frac`; refuses hard negatives mined on the val/test bank or with another front end |
| `lodo.py` | new | Leave-one-day-out: false-track bound and operating point from all 7 non-test days, not just 2 |
| `neossat_satlabel.py` | new | Labels REAL catalogued satellites in NEOSSat frames from their orbits and scores the pipeline on them |
| `external_data.py` | new | Fetches and tests public streak datasets (Frigate, StreaksYoloDataset, HST trails) |
| `terranova_studio.py`, `studio_ui.html` | replace | The review desk (new UI) |
| `frontend_v4.py`, `real_eval.py` | small edits | Accept `v5` (already updated in the project) |

Needs, on top of what you have: `pip install skyfield sgp4 requests` (for the satellite labeller and downloads).

## 1. Front end v5 (the bottleneck now)

Synthetic check, 160 NEOSSat-like pairs (~600 cosmic rays per 1000 x 1000 frame, noise varying 0.4x-1.6x across the
field, star-residual dipoles, PSF sigma 0.6-1.4 px), 1,280 streaks, candidate stage only:

| front end | SNR 5-7 | 7-10 | 10-20 | 20+ | false line candidates / frame |
|---|---|---|---|---|---|
| v4 | 0.28 [0.21, 0.36] | 0.35 [0.28, 0.42] | 0.69 [0.64, 0.74] | 0.95 | 47 |
| v5 | 0.33 [0.26, 0.41] | 0.42 [0.35, 0.50] | 0.82 [0.77, 0.86] | 0.96 | 34 |

Most of the gain comes from the local noise normalisation; the sharp-pixel mask helps little on these frames. Real
frames decide it:

```
R=../real_data/neossat
python frontend_bench.py                                                   # ~1 min, reproduces the table above
python real_eval.py --dir $R/2026046 --dir $R/2026270 --front-end v4 --inject 3000 --repeat 2 --out val_v4_classical.json
python real_eval.py --dir $R/2026046 --dir $R/2026270 --front-end v5 --inject 3000 --repeat 2 --out val_v5_classical.json
```
Adopt v5 if candidate SNR50 is lower with non-overlapping intervals and p>=0 false tracks are not higher. v5
thresholds at k_line - 0.5 (`K_LINE_SHIFT` in `frontend_v5.py`): its significance is measured against local
noise, so the numbers are on a different scale.

## 2. Retrain on v5 candidates, with hard negatives

```
python real_bank.py ... (unchanged; banks/train and banks/val as on Dec 6)
for s in 0 1 2; do python train.py --name real_v5_s$s --seed $s --front-end v5 --init runs/real_v4_s$s/model.pt \
    --steps 3000 --lr 3e-4 --real-bank banks/train --real-frac 0.5 --real-val banks/val > train_v5_s$s.log 2>&1; done
python ensemble.py --runs runs/real_v5_s0 runs/real_v5_s1 runs/real_v5_s2 --out runs/ens_v5 \
    --calib data_cache/realval_val_3000_seed3003_line5.npz
# then mine what ens_v5 still gets wrong, on TRAINING days only, and fine-tune once more
python hard_negatives.py --bank banks/train --onnx runs/ens_v5/terranova_classifier.onnx --front-end v5 --out hardneg/train_v5.npz
for s in 0 1 2; do python train.py --name real_v5h_s$s --seed $s --front-end v5 --init runs/real_v5_s$s/model.pt \
    --steps 1500 --lr 1e-4 --real-bank banks/train --real-val banks/val --hard-neg hardneg/train_v5.npz --hard-frac 0.1; done
```
Look at `hardneg/train_v5_review.npz` first: p >= 0.97 on a real frame may be a real satellite in the bank.
Keep the hard-negative models only if validation says so (AUC, recall@1%FPR, false tracks), not by default.

## 3. A false-alarm number you can defend: leave-one-day-out

```
python lodo.py --days $R/2026 $R/2026039 $R/2026040 $R/2026102 $R/2026265 $R/2026046 $R/2026270 \
    --front-end v5 --init runs/run1/model.pt --dry-run      # check the commands
python lodo.py ... (same, without --dry-run)                # ~7-9 h on an M2; resumable
```
7 folds: each day is evaluated by a model that never saw it (trained on 5 days, validated on 1). Output
`lodo/lodo_summary.md`: false tracks pooled over ~240 difference frames (95% bound ~1.3 per 100 frames at 0,
vs 5.4 on the 2 validation days), recall per SNR bin, SNR50 per day (the consistency number), and the operating
point = lowest p with 0 pooled false tracks there and above. Test days are refused.

## 4. Real labelled data

Catalogued satellites in NEOSSat (best evidence you can get):
```
python neossat_fetch.py --days 2026230 2026231 2026240 2026283 2026286 --target tle --all --out ../real_data/neossat_tle
export SPACETRACK_USER=... SPACETRACK_PASS=...          # free account at space-track.org
python neossat_satlabel.py --dir ../real_data/neossat_tle/2026230 --fetch-tle tle/2026230.tle
python neossat_satlabel.py --dir ../real_data/neossat_tle/2026230 --tle tle/2026230.tle --score --refine \
    --front-end v5 --onnx runs/ens_v5/terranova_classifier.onnx --out satlabels/2026230
```
NEOSSat's own position comes from the header (JPOS keywords), pointing from the header WCS (attitude estimate;
`--refine` fits the offset) or from astrometry.net solutions (`--wcs-dir`, use these for quoted position errors).
Only FINE_POINT frames are scored: if NEOSSat tracked the satellite (FINE_SLEW) the target is a point, not a
streak, and the script lists those frames instead. Output includes `labelled_cutouts.npz`, a real labelled test
set. `--catalog-all` with `--fetch-tle` also labels every other catalogued object that crossed the field.

Public datasets (`python external_data.py list`):
- **Frigate** (figshare 10.6084/m9.figshare.29545667): 2,000 consecutive 16-bit FITS frames of a LEO field,
  ~27.7"/px, 0.5 s exposures: close to Terranova's own camera, and the only public data here that exercises
  3-frame track confirmation. Not labelled. `external_data.py frigate` crops Terranova's 1920 x 1200, registers
  the star drift, runs front end + classifier + tracker and lists every confirmed track for review in the studio.
- **StreaksYoloDataset** (Zenodo 10.5281/zenodo.14047944, CC BY 4.0): 640 x 640 JPEG smart-telescope frames with
  YOLO boxes on every streak. Single frames, so it tests the line stage on real streak shapes (v4 vs v5), not
  the classifier.
- **HST satellite trails** (Zenodo 7474191): a classification table only; a sanity check, not pipeline input.
- Worth requesting: the DRDC set of >30,000 labelled NEOSSat images (Ryall et al., AMOS 2024).

The download code uses Zenodo's and figshare's APIs; it could not be run from here (no network to those sites).
If a download fails, open the DOI in a browser and put the files in the `--out` folder.

## 5. Review desk

```
python terranova_studio.py --run runs/real_v5_s0 --front-end v5        # or --run runs/ens_v5 (scoring only)
```
Queue of observations (left), Image / Compare (swipe) / Difference / Pipeline views, a player and frame strip,
and a review panel per candidate TRACK (the same object linked across frames) with its per-frame score against
your threshold, frame-quality warnings (saturation, dropped data, slewing, radiation bursts, unusual noise) and
three decisions: Escalate (1), Request another view (2), Dismiss (3). A decision labels every frame of the track.
The Practice set is simulated with a known answer: you see right / wrong after each decision, and it never
trains the model. Everything from before is kept: miss tool (M) with front-end / classifier diagnosis, k_line
preview, v3 / v4 / v5 switch, learn now / every N labels with the check-label and guard-set gate, recalibration,
versions and roll-back. New: Export (all decisions and labels as JSON), light / dark theme, pause automatic
learning, quick guide (?).

## Rules that still hold
- Any change to the front end or classifier invalidates p = 0.35: retrain, re-pick p on validation (or LODO).
- Test days 2026021, 2026067, 2026248: one final run, at the end. Never open them in the studio.
