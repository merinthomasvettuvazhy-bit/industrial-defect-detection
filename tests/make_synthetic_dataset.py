"""Create a tiny synthetic texture dataset (MVTec-style layout) for PIPELINE TESTING ONLY.

It lets you verify that training, evaluation, the API and the UI work end to end
without downloading MVTec AD.  Metrics produced on this data say nothing about
real-world performance.

    python tests/make_synthetic_dataset.py
    python model/train.py --category synthetic --data-root tests/synthetic_data --no-pretrained
"""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent / "synthetic_data" / "synthetic"
SIZE = 256
rng = np.random.default_rng(42)


def texture() -> np.ndarray:
    base = rng.normal(128, 12, (SIZE, SIZE)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    base += 10 * np.sin(xx / 9.0)
    img = np.clip(np.stack([base, base * 0.95, base * 0.9], -1), 0, 255).astype(np.uint8)
    return img


def add_scratch(img):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    x1, y1 = rng.integers(30, 220, 2)
    x2, y2 = np.clip([x1 + rng.integers(-70, 70), y1 + rng.integers(30, 80)], 5, SIZE - 5)
    cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)
    img = img.copy(); img[mask > 0] = (235, 235, 235)
    return img, mask


def add_blob(img):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    c = tuple(int(v) for v in rng.integers(50, 206, 2))
    cv2.circle(mask, c, int(rng.integers(10, 22)), 255, -1)
    img = img.copy(); img[mask > 0] = (40, 40, 90)
    return img, mask


def save(path: Path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)


def main():
    for i in range(60):
        save(OUT / "train" / "good" / f"{i:03d}.png", texture())
    for i in range(15):
        save(OUT / "test" / "good" / f"{i:03d}.png", texture())
    for kind, fn in (("scratch", add_scratch), ("blob", add_blob)):
        for i in range(10):
            img, mask = fn(texture())
            save(OUT / "test" / kind / f"{i:03d}.png", img)
            save(OUT / "ground_truth" / kind / f"{i:03d}_mask.png", mask)
    # sample uploads for manual UI testing
    save(OUT.parent / "samples" / "sample_normal.png", texture())
    save(OUT.parent / "samples" / "sample_scratch.png", add_scratch(texture())[0])
    save(OUT.parent / "samples" / "sample_blob.png", add_blob(texture())[0])
    print(f"Synthetic dataset written to {OUT.parent}")


if __name__ == "__main__":
    main()
