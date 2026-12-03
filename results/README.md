# Metric and dataset provenance

`derived_validation_test_summary.csv` is recalculated as the arithmetic mean across checkpoint-level micro-IoUs. It is **not** a pooled prediction across model seeds.

Each per-image record contains thresholded TP, FP, FN, TN. For each checkpoint:
- foreground micro-IoU = sum(TP) / (sum(TP)+sum(FP)+sum(FN))
- micro-Dice = 2 sum(TP) / (2 sum(TP)+sum(FP)+sum(FN))
- precision = sum(TP) / (sum(TP)+sum(FP))
- recall = sum(TP) / (sum(TP)+sum(FN))

The test partition is 1,124 CRACK500 crops; original photo-parent independence has not been authenticated. The inputs were resized to 256×256 and binarized at sigmoid threshold 0.5. All evaluated model checkpoint weights are frozen.

The normalization archives are from different tiled inference/AP protocols and must not be merged into these micro-IoU tables. Some archived manifest metadata contains local Windows filesystem paths; these paths identify the historical experimental setup, not publicly accessible downloads.
