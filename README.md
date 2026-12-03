# Wave-Mamba: reproducibility evidence (second revision)

**Status: research-evidence release candidate; NOT a verified independent retraining reproduction.**

This repository accompanies the experimental study *Wave-Mamba: A Topology-Aware Wavelet–Mamba Framework for Pavement Crack Segmentation*. It provides original model/training source for B0–B3, verified frozen B1/B2 test/validation evaluation source, run configurations, histories, exported pixel-confusion tables, normalization-analysis archives and consistency-check scripts.

**What is verified:** arithmetic and SHA-256 linkage of the original B1/B2 frozen-checkpoint evaluation, 348 CRACK500 validation crops and 1,124 CRACK500 test crops per checkpoint (seeds 42–44), plus 17 archived training/frequency-control histories comprising 200 epoch records.

**What is NOT verified:** clean-environment end-to-end training reproduction, photo-level independence of crop splits, complete CNN/SCSegamba baseline reproduction, exact historical U-Net seed-42 validation replay, public weight distribution rights, official test hard-clDice, or full-model FLOPs.

## Main scientific results

| Training configuration | Validation micro-IoU, mean ± SD | CRACK500 test micro-IoU, mean ± SD |
|---|---:|---:|
| Wave-Mamba B1 (spatial topology) | 63.44 ± 1.50% | 54.18 ± 0.91% |
| Wave-Mamba B2 (Haar extension) | 62.55 ± 1.32% | 51.80 ± 1.69% |

Three seeds (42, 43, 44). These are arithmetic means of separately evaluated checkpoint-level **foreground pooled-pixel micro-IoU** values, with sample SD across three seeds. Test uses 1,124 crops, 256×256 input, fixed sigmoid threshold 0.5; it is not an ensemble and not a photo-level confidence interval.

Archived frequency-recovery best-validation-epoch comparisons:

| Condition | Mean ± sample SD |
|---|---:|
| Aligned high-frequency | 63.68 ± 1.72% |
| Spatially shifted high-frequency | 64.04 ± 1.20% |
| Zeroed high-frequency / LL-only | 62.57 ± 3.92% |

These are three separate 8-epoch fine-tuning runs per condition. These results do not demonstrate a consistent aligned high-frequency benefit.

## Repository contents

- `src/Structure_WaveMamba_B0_B3/main.py` — *original source*, untouched bytes and matching archived SHA-256. B0–B3 architecture and training entry point; soft-clDice skeletonization uses `iters=10`, loss coefficient 0.2.
- `src/historical/Evaluate_CRACK500_B1_B2_Frozen_R2.py` — original CPU test/validation evaluator with the historically used local directory assumptions; included for exact provenance.
- `scripts/evaluate_crack500.py` — portable-path adaptation of that evaluator, source hash checking preserved. **Syntax checked, not rerun against original data in a fresh installation.**
- `scripts/verify_results.py` — standard-library evidence arithmetic auditor, runnable without PyTorch.
- `scripts/build_checkpoint_release.py` — optional **local-only** hash-confirmed six-checkpoint ZIP creator, to be used only if weights may legally be published.
- `configs/` — six B1/B2 recorded training configs; B0/B3 and frequency configs not available in this release.
- `data/split_lists/` — lists of archived train/validation image and mask paths. These are not original photo identity certificates.
- `results/crack500_validation/`, `results/crack500_test/` — six-run summaries, per-image confusion counts and machine-specific provenance manifests.
- `results/training_histories/` — eight B0–B3 histories and nine frequency recovery histories.
- `results/normalization_archives/` — M3-D, M4-A2, M4-B1a result tables/manifests (not full training source for those studies).
- `environments/` — recorded CPU-inference package freeze, not a clean-install tested lockfile.
- `docs/` — scope, dataset, reviewer evidence, distribution and limitation notes.

## Verify the released result tables (no data, weights, or PyTorch needed)

Requires Python 3.10 or newer:

```bash
python scripts/verify_results.py
```

Checks source SHA-256, all 6 per-checkpoint validation runs, all 6 per-checkpoint test runs, sample sizes, confusion-count-to-metric formulas, and all 200 archived training-history epochs.

If you possess original data and checkpoints, verify their recorded hashes too:

```bat
python scripts/verify_results.py --data-root "E:\yolo26\CRACK500" --checkpoints-root "E:\yolo26\WaveMamba_Structure_Runs"
```

## Reproduce frozen evaluation on local datasets and frozen model weights

Put the **official authorized** CRACK500 ZIP files in a directory:

```text
CRACK500/
  traincrop.zip            # for optional training only
  valcrop.zip
  testcrop.zip
```

Keep the six frozen checkpoints under a separate directory:

```text
WaveMamba_Structure_Runs/
  B1_seed42/best_val.pth   B1_seed43/best_val.pth   B1_seed44/best_val.pth
  B2_seed42/best_val.pth   B2_seed43/best_val.pth   B2_seed44/best_val.pth
```

Use a compatible Python environment with PyTorch, TorchVision, Pillow and NumPy (observed values in `environments/`). The original successful reproduction used **CPU**, because the machine's Quadro P600 (`sm_61`) does not support the installed PyTorch 2.9.1+cu128 CUDA kernels.

First preflight validation (read-only):

```bat
python scripts\evaluate_crack500.py --data-root "E:\yolo26\CRACK500" --checkpoints-root "E:\yolo26\WaveMamba_Structure_Runs" --partition val --device cpu --output "E:\yolo26\WM_validation_replay_new" --preflight-only
```

Then actual validation in a **new output directory**:

```bat
python scripts\evaluate_crack500.py --data-root "E:\yolo26\CRACK500" --checkpoints-root "E:\yolo26\WaveMamba_Structure_Runs" --partition val --device cpu --output "E:\yolo26\WM_validation_replay_new"
```

Only after validating the protocol, evaluate the original official test partition, without model/threshold reselection:

```bat
python scripts\evaluate_crack500.py --data-root "E:\yolo26\CRACK500" --checkpoints-root "E:\yolo26\WaveMamba_Structure_Runs" --partition test --device cpu --output "E:\yolo26\WM_test_replay_new"
```

The evaluator **refuses to overwrite its output directory**. For the independently audited historical results, see the included `results/` rather than rerunning inference unnecessarily.

## Original training source

`src/Structure_WaveMamba_B0_B3/main.py` contains the original training entry point (AdamW, BCE + soft Dice; +0.2 soft-clDice in B1–B3, 16 epochs in the B0–B3 study). It requires CUDA; its recorded defaults contain historic Windows paths. See `docs/training_scope.md` before launching anything. Training from scratch was **not independently rerun** as part of this release.

## Citation, data and licensing

The manuscript has not been accepted as of this package's preparation. Cite the published article once available; see `docs/CITATION_STATUS.md`. No third-party dataset images, restricted data, or checkpoint files are included. **No source-code license has been selected by the authors in this package**; publishing under an explicit license and distributing pretrained weights must be approved by the rights holder. See `docs/PUBLISHING_CHECKLIST.md` before making a public repository.

## Scientific integrity

- The source-photo identity of official CRACK500 crop partitions has not been independently authenticated.
- Validation 62.54511396% for B2 is displayed as 62.55% under standard two-decimal rounding.
- The historical U-Net seed-42 validation replay differed slightly at confusion-count level; do not represent it as an exact match.
- The normalization AP experiment is a distinct tiled-inference protocol and does not reproduce the main 256×256 thresholded micro-IoU.
- No claim of state-of-the-art accuracy, statistically established three-seed superiority, real-time deployment, or uniquely causal frequency mechanism is made.

See `docs/EXPERIMENT_SCOPE.md` and `docs/KNOWN_LIMITATIONS.md`.
