# Historical training setup and safety

`src/Structure_WaveMamba_B0_B3/main.py` is byte-identical to the original audited source, including historical paths and its CUDA requirement. It supports B0/B1/B2/B3 and reads `train.txt`, `val.txt`, `traincrop.zip` and `valcrop.zip`.

Recorded original run parameters: 256×256; AdamW LR 0.0003, weight decay 0.01; 16 epochs, seeds 42/43/44 for B1/B2; B0/B3 only seed 42; batch 2. B0 uses BCE + soft Dice, B1–B3 add 0.2 soft-clDice using **10 soft skeleton iterations**.

The code creates or resumes checkpoints in its output path. Do **not** run training using the historical run directory as `--out`, because it may resume/write to existing files. If training is desired, use a separate new output directory and the original authorized dataset files. This release does not guarantee training results will be identical with changed PyTorch/CUDA versions.

The nine frequency-recovery control histories exist, but the full original frequency fine-tuning driver scripts are not bundled and cannot be claimed reproducible from this release alone.
