"""Inference: load trained PatchCore memory banks, score an image, localise and annotate defects."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

import config
from model.patchcore import FeatureExtractor, pick_device, score_images, upsample_map
from model.preprocess import pil_to_tensor, validate_and_open

STATUS_DEFECTIVE = "DEFECTIVE"
STATUS_NORMAL = "NON-DEFECTIVE"
STATUS_UNCERTAIN = "UNCERTAIN"

# BGR colours for OpenCV drawing
COLORS = {STATUS_DEFECTIVE: (60, 60, 235), STATUS_NORMAL: (90, 200, 80), STATUS_UNCERTAIN: (30, 200, 245)}


class ModelUnavailableError(RuntimeError):
    """No trained weights are available (or the requested category is missing)."""


class InferenceError(RuntimeError):
    """Inference failed for a reason unrelated to the user's input."""


class DefectDetector:
    def __init__(self, weights_dir: Path = config.WEIGHTS_DIR, device: str | None = None):
        self.weights_dir = Path(weights_dir)
        self.device = pick_device(device)
        self._lock = threading.Lock()
        self._extractors: dict[bool, FeatureExtractor] = {}
        self._cache: dict[str, dict] = {}

    # ---- model discovery ---------------------------------------------------
    def available_categories(self) -> list[str]:
        return sorted(p.stem for p in self.weights_dir.glob("*.pt"))

    def metrics_for(self, category: str) -> dict | None:
        p = self.weights_dir / f"{category}_metrics.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def category_info(self) -> list[dict]:
        info = []
        for cat in self.available_categories():
            m = self.metrics_for(cat) or {}
            c = m.get("classification_image_level")
            loc = m.get("localization_pixel_level")
            info.append({
                "category": cat,
                "evaluated": c is not None,
                "image_accuracy": c["accuracy"] if c else None,
                "image_auroc": c["image_auroc"] if c else None,
                "precision": c["precision"] if c else None,
                "recall": c["recall"] if c else None,
                "f1": c["f1"] if c else None,
                "pixel_auroc": loc["pixel_auroc"] if loc else None,
                "n_test_images": m.get("n_test_images"),
                "backbone_pretrained": (m.get("meta") or {}).get("backbone_pretrained"),
            })
        return info

    # ---- loading -----------------------------------------------------------
    def _extractor(self, pretrained: bool) -> FeatureExtractor:
        if pretrained not in self._extractors:
            self._extractors[pretrained] = FeatureExtractor(pretrained=pretrained).to(self.device)
        return self._extractors[pretrained]

    def _load(self, category: str) -> dict:
        if category in self._cache:
            return self._cache[category]
        path = self.weights_dir / f"{category}.pt"
        if not path.exists():
            raise ModelUnavailableError(
                f"No trained weights for category '{category}'. Run: python model/train.py --category {category}")
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            ckpt["bank"] = ckpt["bank"].float().to(self.device)
        except Exception as exc:  # corrupted / incompatible checkpoint
            raise ModelUnavailableError(f"Weights for '{category}' could not be loaded: {exc}") from exc
        self._cache[category] = ckpt
        return ckpt

    def health(self) -> dict:
        cats = self.available_categories()
        return {"model_loaded": bool(cats), "categories": cats, "device": str(self.device),
                "backbone": config.BACKBONE}

    # ---- inference ---------------------------------------------------------
    def predict(self, image_path: str | Path, category: str) -> dict:
        """Run PatchCore on one image. Returns the result dict plus an in-memory annotated BGR image."""
        pil = validate_and_open(image_path)  # raises InvalidImageError
        ckpt = self._load(category)
        meta = ckpt["meta"]
        try:
            with self._lock:
                extractor = self._extractor(bool(meta.get("backbone_pretrained", True)))
                x = pil_to_tensor(pil, meta.get("image_size", config.IMAGE_SIZE)).unsqueeze(0).to(self.device)
                scores, grid = score_images(extractor, ckpt["bank"], x)
                amap = upsample_map(grid, meta.get("image_size", config.IMAGE_SIZE))[0].cpu().numpy()
        except Exception as exc:
            raise InferenceError(f"Model inference failed: {exc}") from exc

        score = float(scores[0])
        thr = float(ckpt["threshold"])
        lo, hi = thr * (1 - config.UNCERTAIN_MARGIN), thr * (1 + config.UNCERTAIN_MARGIN)
        if score > hi:
            status = STATUS_DEFECTIVE
        elif score >= lo:
            status = STATUS_UNCERTAIN
        else:
            status = STATUS_NORMAL

        orig = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        h, w = orig.shape[:2]
        boxes = self._find_regions(amap, lo, w, h) if status != STATUS_NORMAL else []
        annotated = self._annotate(orig, amap, boxes, status, score, thr)

        return {
            "status": status,
            "category": category,
            "defect_category": "Unclassified anomaly" if status != STATUS_NORMAL else "None",
            "anomaly_score": round(score, 4),
            "threshold": round(thr, 4),
            "uncertain_band": [round(lo, 4), round(hi, 4)],
            "defect_count": len(boxes),
            "boxes": boxes,
            "annotated_bgr": annotated,
            "backbone_pretrained": bool(meta.get("backbone_pretrained", True)),
        }

    @staticmethod
    def _find_regions(amap: np.ndarray, region_thr: float, w: int, h: int) -> list[dict]:
        # Strong anomalies bleed into neighbouring patches, so the cut-off is the larger of the
        # lower decision bound and a fraction of this image's own peak score.
        cut = max(region_thr, config.REGION_PEAK_FRACTION * float(amap.max()))
        mask = (amap > cut).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        s = amap.shape[0]
        min_area = config.MIN_REGION_FRACTION * s * s
        kept = [c for c in contours if cv2.contourArea(c) >= min_area]
        if not kept:  # keep the strongest region so a flagged image always has a location
            kept = [max(contours, key=cv2.contourArea)]
        boxes = []
        for c in kept:
            x, y, bw, bh = cv2.boundingRect(c)
            region = amap[y:y + bh, x:x + bw]
            boxes.append({
                "x": int(x * w / s), "y": int(y * h / s),
                "w": max(1, int(bw * w / s)), "h": max(1, int(bh * h / s)),
                "peak_score": round(float(region.max()), 4),
            })
        boxes.sort(key=lambda b: -b["peak_score"])
        return boxes

    @staticmethod
    def _annotate(orig: np.ndarray, amap: np.ndarray, boxes: list[dict],
                  status: str, score: float, thr: float) -> np.ndarray:
        h, w = orig.shape[:2]
        # Heatmap is scaled to max(2 x threshold, image peak) so strong anomalies do not saturate.
        norm = np.clip(amap / max(2.0 * thr, float(amap.max())), 0, 1)
        heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(norm, (w, h), interpolation=cv2.INTER_LINEAR)[..., None] * 0.55
        out = (orig * (1 - alpha) + heat * alpha).astype(np.uint8)
        color = COLORS[status]
        t = max(2, round(min(w, h) / 200))
        for i, b in enumerate(boxes, 1):
            cv2.rectangle(out, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), color, t)
            cv2.putText(out, str(i), (b["x"] + 3, max(14, b["y"] - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.5, min(w, h) / 600), color, max(1, t - 1), cv2.LINE_AA)
        label = f"{status}  score {score:.3f} / thr {thr:.3f}"
        scale = max(0.5, min(w, h) / 700)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(out, (0, 0), (tw + 16, th + 16), (30, 30, 30), -1)
        cv2.putText(out, label, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        return out
