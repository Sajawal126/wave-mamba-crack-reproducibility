#!/usr/bin/env python3
"""Read-only CRACK500 evaluation for frozen original Wave-Mamba B1/B2 checkpoints.

Designed from the user's Evaluate_T0_T1_Frozen.py preprocessing and metric
protocol. Does not train, tune thresholds, or modify existing inputs.
Run validation first; review outputs before invoking the test partition.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ARCH_SHA = "cbd84e436b654b518d4c76a82c7e6a3df8dbf285f74dfb6b2cf5480f102f54e8"
THRESHOLD = 0.5
SEEDS = (42, 43, 44)
VARIANTS = ("B1", "B2")
COUNTS = {"val": 348, "test": 1124}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, records, columns):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def inspect_archive(z, partition):
    jpg = {}
    png = {}
    for entry in z.infolist():
        if entry.is_dir():
            continue
        p = Path(entry.filename.replace("\\", "/"))
        ext = p.suffix.lower()
        if ext not in (".jpg", ".png"):
            raise RuntimeError("Unexpected archived file: " + entry.filename)
        stem = p.stem.casefold()
        dictionary = jpg if ext == ".jpg" else png
        if stem in dictionary:
            raise RuntimeError("Duplicate " + ext + " stem: " + stem)
        dictionary[stem] = entry.filename
    if len(jpg) != COUNTS[partition] or len(png) != COUNTS[partition] or set(jpg) != set(png):
        raise RuntimeError(
            f"{partition} pairing/count mismatch: jpg={len(jpg)} png={len(png)} "
            f"jpg_only={sorted(set(jpg)-set(png))[:5]} "
            f"png_only={sorted(set(png)-set(jpg))[:5]}"
        )
    return [(stem, jpg[stem], png[stem]) for stem in sorted(jpg)]


def decode_pair(z, imgname, maskname):
    with Image.open(io.BytesIO(z.read(imgname))) as raw_img:
        original_size = raw_img.size
        rgb = raw_img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(rgb).copy().transpose(2, 0, 1)).float().div_(255)[None]
    with Image.open(io.BytesIO(z.read(maskname))) as raw_mask:
        if raw_mask.size != original_size:
            raise RuntimeError("Image/mask dimensions differ: " + imgname)
        raw = np.asarray(raw_mask.convert("L"))
        vals = np.unique(raw)
        if not np.isin(vals, [0, 255]).all():
            raise RuntimeError(f"Non-binary mask {maskname}: unique levels {vals[:20].tolist()}")
        reduced = raw_mask.convert("L").resize((256, 256), Image.Resampling.NEAREST)
        target = np.asarray(reduced) > 127
    return x, target


def scores(tp, fp, fn):
    return {
        "micro_iou": tp / (tp + fp + fn) if tp + fp + fn else None,
        "micro_dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "micro_precision": tp / (tp + fp) if tp + fp else None,
        "micro_recall": tp / (tp + fn) if tp + fn else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True,
                    help="Directory containing valcrop.zip and testcrop.zip")
    ap.add_argument("--checkpoints-root", type=Path, required=True,
                    help="Directory containing B1_seed42 through B2_seed44 folders")
    ap.add_argument("--partition", choices=("val", "test"), required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    data_path = args.data_root / (args.partition + "crop.zip")
    arch_path = repository_root / "src" / "Structure_WaveMamba_B0_B3" / "main.py"
    run_root = args.checkpoints_root
    expected = [(v, seed, run_root / f"{v}_seed{seed}") for v in VARIANTS for seed in SEEDS]

    if args.output.exists():
        raise SystemExit("REFUSING TO OVERWRITE existing output: " + str(args.output))
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    if not arch_path.is_file():
        raise FileNotFoundError(arch_path)
    architecture_hash = sha256(arch_path)
    if architecture_hash != ARCH_SHA:
        raise RuntimeError(f"Architecture SHA mismatch: {architecture_hash} != {ARCH_SHA}")

    meta = []
    for variant, seed, folder in expected:
        cp = folder / "best_val.pth"
        conf = folder / "configuration.json"
        if not cp.is_file() or not conf.is_file():
            raise FileNotFoundError(f"Missing checkpoint or config in {folder}")
        cfg = json.loads(conf.read_text(encoding="utf-8"))
        for field, expected_value in (("variant", variant), ("seed", seed), ("size", 256)):
            if cfg.get(field) != expected_value:
                raise RuntimeError(f"Config mismatch {conf}: {field}={cfg.get(field)}")
        meta.append({
            "variant": variant,
            "seed": seed,
            "checkpoint": str(cp),
            "checkpoint_sha256": sha256(cp),
            "config": str(conf),
            "config_sha256": sha256(conf),
            "config_values": cfg,
        })

    with zipfile.ZipFile(data_path) as z:
        images = inspect_archive(z, args.partition)
        print("PRECHECK:", args.partition, len(images), "paired images",
              "architecture SHA:", architecture_hash, flush=True)
        for m in meta:
            print(f"{m['variant']} seed {m['seed']}:", m["checkpoint"],
                  m["checkpoint_sha256"], flush=True)
        if args.preflight_only:
            print("PREFLIGHT PASS; no output files written and no model predictions made.")
            return

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA not available; activate your previously used GPU environment")
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
        sys.path.insert(0, str(arch_path.parent.resolve()))
        from main import Net

        # Prepare models before exposing test results or creating any output directory.
        loaded = []
        for m in meta:
            state = torch.load(m["checkpoint"], map_location="cpu", weights_only=True)
            model = Net(m["variant"])
            model.load_state_dict(state, strict=True)
            loaded.append((m, model.to(args.device).eval()))

        args.output.mkdir(parents=True, exist_ok=False)
        details = []
        summary = []
        with torch.inference_mode():
            for m, model in loaded:
                tp = fp = fn = tn = empty = 0
                for i, (stem, imagename, maskname) in enumerate(images, 1):
                    x, y = decode_pair(z, imagename, maskname)
                    logits = model(x.to(args.device))
                    if tuple(logits.shape) != (1, 1, 256, 256):
                        raise RuntimeError("Unexpected output shape: " + str(tuple(logits.shape)))
                    p = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
                    if p.dtype != np.float32 or not np.isfinite(p).all():
                        raise RuntimeError("Invalid probability map for " + stem)
                    pred = p >= THRESHOLD
                    a = int((pred & y).sum())
                    b = int((pred & ~y).sum())
                    c = int((~pred & y).sum())
                    d = int((~pred & ~y).sum())
                    tp += a; fp += b; fn += c; tn += d
                    empty += int(not pred.any())
                    details.append({
                        "variant": m["variant"], "seed": m["seed"],
                        "partition": args.partition, "stem": stem, "tp": a,
                        "fp": b, "fn": c, "tn": d, "empty_prediction": int(not pred.any()),
                        **scores(a, b, c),
                    })
                    if i % 200 == 0 or i == len(images):
                        print(m["variant"], m["seed"], i, "/", len(images), flush=True)
                record = {
                    "variant": m["variant"], "seed": m["seed"],
                    "partition": args.partition, "n_images": len(images),
                    "threshold": THRESHOLD, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "empty_predictions": empty, **scores(tp, fp, fn)
                }
                summary.append(record)
                print("RESULT", record, flush=True)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "Evaluate_CRACK500_B1_B2_Frozen_R2.py",
        "partition": args.partition,
        "dataset": str(data_path),
        "dataset_sha256": sha256(data_path),
        "architecture": str(arch_path),
        "architecture_sha256": architecture_hash,
        "checkpoint_records": meta,
        "threshold": THRESHOLD,
        "resize": [256, 256],
        "image": "RGB BILINEAR float32 /255",
        "mask": "grayscale NEAREST >127; raw labels required to be 0/255",
        "inference": "frozen weights; model.eval(); sigmoid; >=0.5; global pooled pixel counts",
        "device": args.device,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pillow_version": Image.__version__,
        "metrics": "pooled global micro IoU/Dice/precision/recall; hard-clDice not evaluated",
        "note": "Original validation-selected checkpoints; no test-based tuning.",
    }
    write_csv(args.output / "summary.csv", summary, list(summary[0]))
    write_csv(args.output / "per_image.csv", details, list(details[0]))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print("COMPLETE:", args.output, flush=True)


if __name__ == "__main__":
    main()
