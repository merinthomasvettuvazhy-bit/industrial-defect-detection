"""Build and evaluate PatchCore memory banks from MVTec AD.

Usage (from the project root, virtual environment active):

    python model/train.py --category bottle
    python model/train.py --all
    python model/train.py --category bottle --device cuda --coreset-ratio 0.1

Dataset layout expected under dataset/mvtec_ad/:
    <category>/train/good/*.png
    <category>/test/good/*.png
    <category>/test/<defect_type>/*.png
    <category>/ground_truth/<defect_type>/<name>_mask.png

Outputs (model/weights/):
    <category>.pt            memory bank + calibrated threshold + metadata
    <category>_metrics.json  metrics measured on the MVTec test split

"Training" PatchCore means building a memory bank of defect-free patch features;
there is no gradient descent.  The threshold is calibrated ONLY on held-out
defect-free training images, never on the test split.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

import config
from model.patchcore import (FeatureExtractor, greedy_coreset, pick_device,
                             score_images, upsample_map)
from model.preprocess import InvalidImageError, load_tensor

IMG_EXT = {".png", ".jpg", ".jpeg"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMG_EXT)


def batches(paths: list[Path], size: int):
    for i in range(0, len(paths), size):
        chunk = paths[i:i + size]
        yield chunk, torch.stack([load_tensor(p) for p in chunk])


def extract_all(extractor, paths, device, batch_size):
    feats = []
    for _, x in batches(paths, batch_size):
        f, _ = extractor(x.to(device))
        feats.append(f.reshape(-1, f.shape[-1]).cpu())
    return torch.cat(feats)


def score_paths(extractor, bank, paths, device, batch_size, want_maps=False):
    scores, maps = [], []
    for _, x in batches(paths, batch_size):
        s, grid = score_images(extractor, bank, x.to(device))
        scores.extend(s.cpu().tolist())
        if want_maps:
            maps.append(upsample_map(grid).cpu().numpy())
    return np.array(scores), (np.concatenate(maps) if want_maps else None)


def evaluate(extractor, bank, threshold, cat_dir: Path, device, batch_size) -> dict:
    test_dir = cat_dir / "test"
    paths, labels, types, masks = [], [], [], []
    for type_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        for img in list_images(type_dir):
            paths.append(img)
            types.append(type_dir.name)
            labels.append(0 if type_dir.name == "good" else 1)
            if type_dir.name == "good":
                masks.append(np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=bool))
            else:
                mp = cat_dir / "ground_truth" / type_dir.name / f"{img.stem}_mask.png"
                if mp.exists():
                    m = Image.open(mp).convert("L").resize(
                        (config.IMAGE_SIZE, config.IMAGE_SIZE), Image.NEAREST)
                    masks.append(np.asarray(m) > 0)
                else:
                    masks.append(None)
    labels = np.array(labels)
    if len(set(labels.tolist())) < 2:
        raise RuntimeError("Test split needs both good and defective images to evaluate.")

    scores, maps = score_paths(extractor, bank, paths, device, batch_size, want_maps=True)
    preds = (scores > threshold).astype(int)

    result = {
        "n_test_images": int(len(paths)),
        "n_test_good": int((labels == 0).sum()),
        "n_test_defective": int((labels == 1).sum()),
        "classification_image_level": {
            "note": "Binary good-vs-defective decision at the calibrated threshold.",
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(labels, preds)),
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
            "f1": float(f1_score(labels, preds, zero_division=0)),
            "confusion_matrix": {
                "labels": ["good", "defective"],
                "matrix": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
            },
            "image_auroc": float(roc_auc_score(labels, scores)),
        },
    }

    per_type = {}
    for t in sorted(set(types) - {"good"}):
        idx = [i for i, x in enumerate(types) if x == t]
        per_type[t] = {"n": len(idx), "detection_rate": float(preds[idx].mean())}
    result["detection_rate_per_defect_type"] = per_type

    valid = [i for i, m in enumerate(masks) if m is not None]
    if valid:
        gt = np.stack([masks[i] for i in valid]).reshape(-1)
        pm = maps[valid].reshape(-1)
        rng = np.random.default_rng(0)
        if gt.size > 2_000_000:  # subsample for memory; AUROC estimate stays unbiased
            sel = rng.choice(gt.size, 2_000_000, replace=False)
            gt, pm = gt[sel], pm[sel]
        if gt.any() and (~gt).any():
            result["localization_pixel_level"] = {
                "note": "Pixel-wise anomaly map vs ground-truth masks (defective + good images).",
                "pixel_auroc": float(roc_auc_score(gt, pm)),
            }
    return result


def train_category(category: str, args) -> dict:
    cat_dir = Path(args.data_root) / category
    train_dir = cat_dir / "train" / "good"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Missing {train_dir}. See dataset/README.md for dataset setup.")
    paths = list_images(train_dir)
    min_needed = config.MIN_HOLDOUT + 10
    if len(paths) < min_needed:
        raise RuntimeError(f"Need at least {min_needed} training images, found {len(paths)}.")

    device = pick_device(args.device)
    print(f"[{category}] device={device}  train images={len(paths)}")
    extractor = FeatureExtractor(pretrained=not args.no_pretrained).to(device)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(paths))
    n_hold = max(config.MIN_HOLDOUT, int(len(paths) * config.HOLDOUT_FRACTION))
    hold = [paths[i] for i in order[:n_hold]]
    fit = [paths[i] for i in order[n_hold:]]

    t0 = time.time()
    print(f"[{category}] extracting features from {len(fit)} images ...")
    feats = extract_all(extractor, fit, device, args.batch_size)
    print(f"[{category}] {feats.shape[0]} patches -> coreset ratio {args.coreset_ratio}")
    bank = greedy_coreset(feats, args.coreset_ratio, device, seed=args.seed)
    del feats
    bank = bank.to(device)
    print(f"[{category}] memory bank: {tuple(bank.shape)}  ({time.time() - t0:.0f}s)")

    hold_scores, _ = score_paths(extractor, bank, hold, device, args.batch_size)
    threshold = float(max(hold_scores.mean() + config.THRESHOLD_STD_MULT * hold_scores.std(),
                          hold_scores.max()))
    print(f"[{category}] threshold={threshold:.4f} from {len(hold)} held-out normal images")

    ckpt = {
        "bank": bank.half().cpu(),
        "threshold": threshold,
        "category": category,
        "meta": {
            "backbone": config.BACKBONE,
            "backbone_pretrained": not args.no_pretrained,
            "image_size": config.IMAGE_SIZE,
            "feature_dim": config.FEATURE_DIM,
            "coreset_ratio": args.coreset_ratio,
            "n_fit_images": len(fit),
            "n_holdout_images": len(hold),
            "holdout_score_mean": float(hold_scores.mean()),
            "holdout_score_std": float(hold_scores.std()),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "dataset": "MVTec AD" if not args.no_pretrained else str(args.data_root),
        },
    }
    config.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, config.WEIGHTS_DIR / f"{category}.pt")

    metrics = {"category": category, "evaluated_at": datetime.now(timezone.utc).isoformat(),
               "meta": ckpt["meta"]}
    if (cat_dir / "test").is_dir():
        print(f"[{category}] evaluating on the test split ...")
        metrics.update(evaluate(extractor, bank, threshold, cat_dir, device, args.batch_size))
        c = metrics["classification_image_level"]
        print(f"[{category}] image AUROC={c['image_auroc']:.4f} acc={c['accuracy']:.4f} "
              f"P={c['precision']:.4f} R={c['recall']:.4f} F1={c['f1']:.4f}")
        if "localization_pixel_level" in metrics:
            print(f"[{category}] pixel AUROC={metrics['localization_pixel_level']['pixel_auroc']:.4f}")
    else:
        metrics["note"] = "No test split found; model was not evaluated."
        print(f"[{category}] WARNING: no test split, model not evaluated.")

    with open(config.WEIGHTS_DIR / f"{category}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Build PatchCore memory banks and evaluate them.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--category", help="MVTec AD category, e.g. bottle")
    g.add_argument("--all", action="store_true", help="Train every category folder found")
    ap.add_argument("--data-root", default=str(config.DATASET_DIR))
    ap.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--coreset-ratio", type=float, default=config.CORESET_RATIO)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true",
                    help="FOR PIPELINE TESTING ONLY: random backbone instead of ImageNet weights.")
    args = ap.parse_args()

    root = Path(args.data_root)
    if args.all:
        cats = sorted(p.name for p in root.iterdir() if (p / "train" / "good").is_dir()) if root.is_dir() else []
        if not cats:
            sys.exit(f"No categories found in {root}. See dataset/README.md.")
    else:
        cats = [args.category]

    failed = 0
    for c in cats:
        try:
            train_category(c, args)
        except (FileNotFoundError, RuntimeError, InvalidImageError) as exc:
            failed += 1
            print(f"[{c}] FAILED: {exc}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
