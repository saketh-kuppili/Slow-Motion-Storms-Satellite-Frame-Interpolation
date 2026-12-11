# Slow-Motion Storms

Frame interpolation for geostationary infrared satellite imagery: given two GOES ABI Band 13 images
10 minutes apart, reconstruct the nine real 1-minute mesoscale frames between them, and check whether
the storm features forecasters rely on survive.

Every method is scored twice: with standard image metrics, and with storm metrics fixed in a written
spec before any results: coldest-spot error, cold-area overlap, edge sharpness, overshooting-top
agreement and cooling rate.

Team: Saketh Kuppili and Akanksh Daggupati.

## Main findings

1. **Standard metrics and storm metrics disagree.** Optical flow has lower pixel error than zero-shot
   RIFE, but leaves the storm's coldest spot about twice as warm. This held in 11 of 11 GOES storms
   (sign test p ≈ 0.001).
2. **Fine-tuning on a pixel loss warms the storm core.** It lowers pixel error but warms the coldest
   spot by 0.73 K (95% CI 0.64–0.85) on held-out storms. A diagnostic traces this to RIFE's learned
   blend, which averages two slightly misaligned cold spots: the "double penalty" of pixel losses.
   Weighting cold pixels more does not help.
3. **A position-free cold-tail loss removes the trade-off.** Comparing the sorted coldest 1% of pixels,
   wherever they sit, cuts core warming by 1.06 K (CI 0.96–1.20) at a 0.04 K pixel-error cost on
   held-out storms. Validation predicted 1.05 K. The model beats zero-shot RIFE on both pixel and core
   accuracy, and carries over to a GOES-19 storm and to Himawari-9 typhoons.

### Results on the 4 held-out test storms (scored once, after a freeze)

| Method | Rapid-change MAE (K) | Coldest-spot error (K) | Top F1 |
|---|---|---|---|
| Linear blend | 5.598 | +1.326 | 0.451 |
| Optical flow (Farneback) | 1.706 | +1.338 | 0.491 |
| RIFE v4.25, zero-shot | 2.051 | +0.581 | 0.579 |
| RIFE fine-tuned (L1) | 1.605 | +1.312 | 0.497 |
| RIFE fine-tuned + refinement U-Net (L1) | **1.534** | +1.273 | 0.539 |
| **RIFE fine-tuned + refinement (cold-tail loss)** | 1.577 | **+0.211** | **0.589** |

Coldest-spot error: predicted minus true coldest temperature in the storm; positive = too warm, 0 is best.
Rapid-change MAE is the spec's primary pixel metric. Full tables with block-bootstrap confidence
intervals are in `dataset_prep/reports/final/`.

![Pixel accuracy vs storm-core accuracy on the test storms](dataset_prep/reports/final/test/fig_core_error.png)

**On new data, never used in development:**
- GOES-19 test storm (models trained on GOES-16): core error +0.25 K, vs +1.68 K for the previous best.
- Himawari-9, 3 typhoons, 43 windows: +0.03 K, vs +0.55 K for the previous best.

**What did not work:**
- Cold-weighted loss: no effect.
- Cold-wins blending: failed its pre-set accuracy rule.
- Fusion of two models: works, but dominated by the cold-tail model.
- Two extra neighbour frames (hypothesis H2): core slightly worse (+0.17 K on test).

**Honest costs:**
- The cold-tail model adds some extra top-like spots (top precision 0.74 → 0.64), outweighed by higher
  recall (top F1 +0.05).
- Its validation core error (−0.007 K) was optimistic; on test it is +0.21 K.

`progress.md` holds the phase-by-phase log and a one-page summary for the report.
`dataset_prep/docs/decisions.md` records every choice and why, including the rules fixed before results.

## Data

| Split | Storms |
|---|---|
| Train (5) | E01 Midwest derecho 2020, E02 Hurricane Ida 2021, E03 Mayfield tornado outbreak 2021, E05 Hurricane Ian 2022, E07 Nebraska–Iowa outbreak 2024 |
| Validation (2) | E06 Rolling Fork supercell 2023, E08 Hurricane Helene 2024 |
| Test (4) | E04 Northern Plains derecho 2022, E09 Hurricane Milton 2024, B05 March 2025 outbreak, G01 GOES-19 tornado day 2026 |
| Himawari-9 (3) | Typhoons Mawar 2023, Lan 2023, Shanshan 2024 (generalization only, never trained on) |

GOES-16/19 Band 13 (10.3 µm), 1-minute mesoscale scans, 6 hours per storm: 4,313 scans, 763 windows,
3,052 patches of 256 × 256. Storms are split whole, and the test storms are locked in code until the
final evaluation.

## Repository layout

```
dataset_prep/                 the project (data pipeline, metrics, models, evaluation)
  configs/                    dataset spec, storm list, event-level splits, research questions
  src/sms/                    the Python package
    config, acquire, preprocess, dataset, validate   data pipeline (GOES download → windows → patches)
    metrics.py                image metrics, cold-core metrics, overshooting-top detector, cooling scores
    baselines.py              linear blend, optical flow, fusion core mask
    rife.py, models.py        zero-shot RIFE wrapper, cold-wins blending, refinement U-Net
    train.py                  fine-tuning: L1, cold-weighted and cold-tail losses
    evaluate.py               scores any method on a split; block-bootstrap confidence intervals
    himawari.py               scores methods, unchanged, on Himawari-9 typhoons
    torch_data.py             PyTorch dataset over the built index
  scripts/                    event selection, cold-core check, blend diagnostic, report, GIFs
  tests/                      pytest suite (synthetic data and saved results; runs in ~11 s)
  reports/                    every result: eval/ (per method), final/ (tables, figures, GIFs), train/ (logs)
  docs/decisions.md           decision log
jap_download.py               Himawari-9 Target-area band 13 downloader
progress.md                   phase-by-phase log and final summary
```

Satellite data, trained checkpoints and RIFE's code are not in git; the steps below rebuild them.
Pipeline details for each `sms` command: [`dataset_prep/README.md`](dataset_prep/README.md).

## How to run everything

Commands are for **Windows PowerShell**. On macOS or Linux, activate the venv with
`source .venv/bin/activate`, write `$env:FINAL_TEST = "1"` as `export FINAL_TEST=1`, and run the
`foreach` loops as `for r in ...; do ...; done`. Unless a step says otherwise, run commands from
`dataset_prep`.

### 1. Requirements

- Python 3.10–3.13 and Git.
- An NVIDIA GPU for RIFE and training (tested on an RTX 3060, 12 GB). Data, baselines and tests run on CPU.
- About 5 GB of disk for GOES data and 0.5 GB for Himawari.
- On Windows, use a short folder path (for example `C:\sms`): the satellite file names are long.

### 2. Install

```powershell
git clone -b cinema https://github.com/saketh-kuppili/Slow-Motion-Storms-Satellite-Frame-Interpolation.git
cd Slow-Motion-Storms-Satellite-Frame-Interpolation\dataset_prep
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run scripts, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

Install PyTorch for your GPU first (copy the exact command for your CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/)), then the project:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev,eval]"
pip install satpy
python -c "import torch; print(torch.cuda.is_available())"
```

The last line should print `True`. `satpy` is needed only for Himawari.

### 3. Get RIFE

From the top folder, clone Practical-RIFE next to `dataset_prep`:

```powershell
cd ..
git clone https://github.com/hzwer/Practical-RIFE
cd dataset_prep
```

Download the **v4.25** model from the
[Practical-RIFE model list](https://github.com/hzwer/Practical-RIFE#trained-model), unzip it, and put
its four files in `Practical-RIFE\train_log\`: `flownet.pkl`, `IFNet_HDv3.py`, `RIFE_HDv3.py` and
`refine.py`. Skip RIFE's own `pip install -r requirements.txt`: it pins old versions.

### 4. Build the dataset (about 1.65 GB download)

```powershell
sms spec
sms download --events E01 E02 E03 E04 E05 E06 E07 E08 E09 B05 G01
sms manifest-verify
sms process
sms build-dataset
sms validate-dataset
sms summarize
```

`sms summarize` should print **11 events, 4313 scans, 763 windows, 3052 patches**. `manifest-verify`
lists about 96 missing *coverage* files from storm selection; that is expected.

### 5. Run the tests

```powershell
pytest --durations=10
```

61 tests, about 11 s. On a fresh clone, tests that read results from later steps fail until those
steps have run. With all results present, 60 pass: the one failure is a project rule, not a code
error. One commit bundled two tasks (181 lines; each task was under the 150-line limit), documented in
`progress.md` rather than fixed by rewriting history after the frozen test run.

### 6. Check the storm metrics on real frames

```powershell
python scripts/check_cold_cores.py
python scripts/check_science_metrics.py
```

The first confirms every storm reaches below 205 K. The second runs the overshooting-top detector and
the cooling code on real frames only (`reports/science_check/`).

### 7. Baselines and zero-shot RIFE

```powershell
python -m sms.evaluate run --method blend
python -m sms.evaluate run --method flow
python -m sms.evaluate run --method rife --device cuda
python -m sms.evaluate table
```

Runs score the validation split by default; add `--split train` for the train storms. Results go to
`reports/eval/<split>/<method>/`. A full RIFE run takes about 3 minutes on an RTX 3060.

### 8. Train

Test the setup first (3 steps, under a minute):

```powershell
python -m sms.train --run smoke --model rife --loss cold --dry-run --device cuda
```

Then the runs, about 50 minutes each. Refinement runs need their base run's checkpoint, so keep this
order:

```powershell
python -m sms.train --run ft_l1   --model rife --loss l1   --device cuda
python -m sms.train --run ft_cold --model rife --loss cold --device cuda
python -m sms.train --run ft_tail --model rife --loss tail --device cuda
python -m sms.train --run ft_l1_ref      --model refine --base rife --base-ckpt runs/ft_l1/best.pt   --loss l1   --device cuda
python -m sms.train --run ft_cold_ref    --model refine --base rife --base-ckpt runs/ft_cold/best.pt --loss cold --device cuda
python -m sms.train --run ft_tail_ref    --model refine --base rife --base-ckpt runs/ft_tail/best.pt --loss tail --device cuda
python -m sms.train --run ft_tail_ref_4f --model refine --base rife --base-ckpt runs/ft_tail/best.pt --loss tail --context --device cuda
```

| Option | Meaning |
|---|---|
| `--loss l1` | Charbonnier (smooth L1) on pixels |
| `--loss cold` | L1 with pixels below 220 K weighted 5× |
| `--loss tail` | L1 plus an L1 between the sorted coldest 1% of pixels per patch (position-free) |
| `--model refine` | small U-Net that corrects a frozen base model |
| `--context` | refinement also sees the frames 10 minutes before and after |

Checkpoints go to `runs/<run>/` (best by validation rapid-change MAE); logs to `reports/train/<run>/`.
Run training from `dataset_prep`, since the `--base-ckpt` paths are relative.

### 9. Score the trained models and the no-training fixes

```powershell
foreach ($r in "ft_l1", "ft_cold", "ft_l1_ref", "ft_cold_ref", "ft_tail", "ft_tail_ref", "ft_tail_ref_4f") { python -m sms.evaluate run --method ckpt --checkpoint runs/$r/best.pt --device cuda }
python -m sms.evaluate run --method ckpt --checkpoint runs/ft_tail_ref/best.pt --context-only --device cuda
python -m sms.evaluate run --method fusion --checkpoint runs/ft_l1_ref/best.pt --device cuda
foreach ($tau in 0.5, 1, 2, 4, 8) { python -m sms.evaluate run --method coldwins --tau $tau --device cuda }
python scripts/diagnose_blend.py --device cuda
python scripts/diagnose_blend.py --device cuda --checkpoint runs/ft_l1/best.pt
```

- `--context-only` scores the 2-frame model on exactly the windows the 4-frame model sees.
- `fusion` uses zero-shot RIFE inside the storm core and a trained model elsewhere.
- `coldwins` reweights RIFE's blend so the colder warped frame wins.
- `diagnose_blend.py` measures the core error of RIFE's warped frames before and after blending.

### 10. Himawari-9 typhoons

From the **top folder**, download three typhoons (about 0.4 GB):

```powershell
cd ..
python jap_download.py --start 2023-05-24T00:00 --hours 6 --name mawar
python jap_download.py --start 2023-08-14T12:00 --hours 6 --name lan
python jap_download.py --start 2024-08-28T12:00 --hours 6 --name shanshan
cd dataset_prep
```

Check that each printed box center follows the typhoon. Then score the methods unchanged:

```powershell
python -m sms.himawari --method blend
python -m sms.himawari --method flow
python -m sms.himawari --method rife --device cuda
foreach ($r in "ft_l1", "ft_l1_ref", "ft_tail", "ft_tail_ref") { python -m sms.himawari --method ckpt --checkpoint runs/$r/best.pt --device cuda }
python -m sms.himawari --gif --checkpoint runs/ft_tail_ref/best.pt --device cuda
```

### 11. Report tables, figures and GIFs

```powershell
python scripts/make_report.py --split train
python scripts/make_report.py --split validation
python scripts/make_report.py --split himawari
python scripts/make_gif.py --device cuda
python scripts/make_gif.py --device cuda --failure ft_l1_ref
```

Outputs go to `reports/final/<split>/`: `results_table.md`, `per_event.md`, `ci_table.md`
(95% block-bootstrap intervals), `paired_differences.md`, `failure_cases.csv`, the figures and the GIFs.

### 12. The test storms (run once)

Test storms load only with `FINAL_TEST=1`. Freeze every choice first: we recorded checkpoint hashes in
`reports/final/checkpoint_hashes.txt` and tagged that commit `frozen`. Then:

```powershell
$env:FINAL_TEST = "1"
python -m sms.evaluate run --method blend --split test
python -m sms.evaluate run --method flow --split test
python -m sms.evaluate run --method rife --split test --device cuda
foreach ($r in "ft_l1", "ft_cold", "ft_l1_ref", "ft_cold_ref", "ft_tail", "ft_tail_ref", "ft_tail_ref_4f") { python -m sms.evaluate run --method ckpt --checkpoint runs/$r/best.pt --split test --device cuda }
python -m sms.evaluate run --method ckpt --checkpoint runs/ft_tail_ref/best.pt --context-only --split test --device cuda
python -m sms.evaluate run --method fusion --checkpoint runs/ft_l1_ref/best.pt --split test --device cuda
python scripts/make_report.py --split test
Remove-Item Env:FINAL_TEST
```

## Limits

- 2 validation and 4 test storms.
- The confidence intervals resample windows within storms, so they do not capture storm-to-storm
  variation (the storm-level counts above cover that).
- One training run per setting.
- The overshooting-top detector is a simplified Bedka et al. (2010) rule; its results are agreement
  with that detector, not ground truth.
- Band 8 was not added.

## Data and credits

- GOES-16/19 ABI L1b and CMIP, and Himawari-9 AHI L1b: NOAA Open Data Dissemination on AWS.
- Storm tracks and reports: NOAA NHC (HURDAT2) and SPC.
- RIFE: Huang et al., Practical-RIFE.
- Overshooting-top rule: Bedka et al. (2010), *J. Appl. Meteor. Climatol.* 49, 181–202.

No licence has been chosen yet.
