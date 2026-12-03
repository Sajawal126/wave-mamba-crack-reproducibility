# Evidence coverage / experiment status

| Study | What is included | Reproduction level |
|---|---|---|
| Original B0–B3 | Historical `main.py`, B0/B3 and B1/B2 histories; B1/B2 configs | Original training histories internally audited; clean training rerun not done |
| B1/B2 validation | 348 crops × 6 checkpoints, per-image pooled counts, summary, manifests | Frozen CPU inference replay completed locally; released arithmetic verified |
| B1/B2 test | 1,124 crops × 6 checkpoints, per-image pooled counts, summary, manifests | Frozen CPU inference completed locally; released arithmetic verified |
| Three-condition HF recovery | 9 eight-epoch histories | Mean ± sample SD derived from each run's best validation epoch |
| Frozen frequency ablations | Manuscript findings, not bundled primary intervention output/implementation | Not independently runnable from this release |
| M3-D | CRACK500/CFD normalization AP CSVs and manifests | Table-level reproducibility; no full environment/checkpoints supplied |
| M4-A2 | CNN cross-family control CSVs and manifests | Table-level reproducibility; original CNN checkpoint distribution unverified |
| M4-B1a | Historical diagnostic comparison/tiling logs | Arithmetic and diagnostic provenance; not a full original image distribution |
| Historical U-Net validation replay | Audit tables | Exact comparison **failed** for seed 42; minor deviation remains |
| Matched official CRACK500 test for CNN/SCSegamba | Not available | Not evaluated |
| Official CRACK500 test hard-clDice | Not available | Not evaluated |
| Verified original source-photo ancestry | Not available | Not established |
| Full FLOPs/profile reproducibility | Not available | No validated full-model FLOPs |

Full original training and normalization code for every later study is **not** in this ZIP. Missing primary artifacts are disclosed rather than simulated.
