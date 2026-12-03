# Known limitations (do not remove when releasing)

1. This repository proves **traceable frozen-checkpoint inference**, not independently validated retraining.
2. The six B1/B2 `best_val.pth` files are excluded until authors verify redistribution permission and distribute via GitHub Releases or another approved archive.
3. No CRACK500 or external original images/masks are redistributed. Official test crops are held out by published partition, not authenticated as photo-parent-disjoint.
4. A frozen U-Net seed-42 validation reproduction attempt did **not** exactly match its historical confusion matrix (reported absolute IoU deviation ~1.1e-5). This discrepancy is not resolved.
5. Three-run seed standard deviations are descriptive; no photo-level cluster bootstrap, confident treatment-effect inference, or matched controlled architecture causal claim is provided.
6. Wavelet-aligned high-frequency control did not outperform shifted high-frequency control consistently.
7. The parameter count and recorded latencies do not establish cross-runtime efficiency superiority. Full-model FLOPs and real-time edge deployment have not been validated.
8. Missing weather-specific stratification, test hard-clDice, CNN test comparators and authenticated source-photo mapping are limitations, not hidden completed experiments.
9. `pip_freeze` was recorded from the working CPU environment (Torch 2.9.1+cu128), which detected but could not execute CUDA kernels on Quadro P600 (`sm_61`). Exact original training environment is not recovered.
10. The portable-path evaluator has passed syntax checking; no fresh third-party clean-install replay has been performed.
