# Dataset setup (MVTec AD)

This project is trained on **MVTec Anomaly Detection (MVTec AD)**, 15 industrial
categories (bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut,
pill, screw, tile, toothbrush, transistor, wood, zipper). Training images are
defect-free; test images contain labelled defects with pixel-level masks.

## Download

1. Open <https://www.mvtec.com/company/research/datasets/mvtec-ad> and download
   the dataset (free for non-commercial / academic use; license: CC BY-NC-SA 4.0).
   Accept the license and download `mvtec_anomaly_detection.tar.xz` (about 4.9 GB),
   or an individual category archive.
2. Extract it so the layout is exactly:

```
dataset/mvtec_ad/
    bottle/
        train/good/000.png ...
        test/good/000.png ...
        test/broken_large/000.png ...
        test/contamination/000.png ...
        ground_truth/broken_large/000_mask.png ...
    carpet/ ...
```

PowerShell (after downloading to your Downloads folder; Windows 10/11 ships `tar`):

```powershell
mkdir dataset\mvtec_ad
tar -xf "$env:USERPROFILE\Downloads\mvtec_anomaly_detection.tar.xz" -C dataset\mvtec_ad
```

If the archive creates an extra top-level folder, move the category folders so that
`dataset\mvtec_ad\bottle\train\good` exists.

## Which defects can the system report?

PatchCore is **unsupervised**: it learns only what a *normal* surface looks like, so
it detects and localises *anything that deviates*. It does **not** classify defect
types (scratch vs. crack vs. dent). MVTec's folder names (e.g. `scratch`, `crack`,
`broken_large`) are used only to report per-type *detection rates* during evaluation.
Detected anomalies are stored as "Unclassified anomaly".

For genuine defect-type classification, a labelled dataset such as NEU Surface Defect
Database (scratches, inclusions, patches, pitted surface, crazing, rolled-in scale)
and a supervised CNN would be required. That is out of scope for this project.

## Testing without MVTec

`python tests/make_synthetic_dataset.py` creates a small synthetic dataset to verify
the pipeline. Models trained on it (with `--no-pretrained`) are flagged "TEST ONLY"
in the UI and their metrics must not be reported as real performance.
