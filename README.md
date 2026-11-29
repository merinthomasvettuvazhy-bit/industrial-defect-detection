# Industrial Defect Detection System

An end-to-end surface inspection application: upload a product image, get a
DEFECTIVE / NON-DEFECTIVE / UNCERTAIN decision, an anomaly score, defect locations
(heatmap + bounding boxes), stored history, analytics and PDF/CSV reports.

## 1. Approach

| Item | Choice |
|---|---|
| Method | **PatchCore** (Roth et al., CVPR 2022), unsupervised anomaly detection |
| Backbone | torchvision WideResNet-50-2, ImageNet pretrained, frozen (layer2 + layer3) |
| Framework | PyTorch (used throughout) |
| Dataset | **MVTec AD**: defect-free training images, labelled test images with pixel masks |
| Decision | image anomaly score = max patch distance to a coreset memory bank of normal patches |
| Localisation | patch scores upsampled and smoothed into an anomaly map; thresholded into regions and boxes |

**Why PatchCore + MVTec AD?** Real factories have few defect samples and many unseen
defect types. PatchCore needs only normal images, needs no gradient training (a
memory bank is built in minutes), and gives both image-level detection and
pixel-level localisation. MVTec AD is the standard benchmark with the matching
labels (image labels and pixel masks) needed to evaluate both honestly.

**What it can and cannot do**
- It detects and localises deviations from normal for each trained product category.
- It does **not** name the defect type. Flagged images are stored as "Unclassified
  anomaly". Per-type *detection rates* are measured during evaluation only.
- One memory bank is trained per product category (`model/weights/<category>.pt`);
  the user selects the category when uploading.
- The anomaly score is a feature-space distance, **not** a probability. No
  confidence percentage is invented.
- Status logic: score above `threshold x 1.1` is DEFECTIVE; within +/-10 % of the
  threshold is UNCERTAIN; below `threshold x 0.9` is NON-DEFECTIVE. The threshold is
  calibrated on held-out normal training images only (`max(mean + 3 std, max)`),
  never on the test split.
- A fresh clone has **no trained weights**. The app starts, shows "No trained model",
  and refuses to analyse until you train. Dashboard accuracy comes only from
  `model/weights/<category>_metrics.json` written by `train.py`.

## 2. Project structure

```
industrial-defect-detection/
├── app.py                  Flask app + REST API
├── config.py               paths, limits, model constants
├── reports.py              CSV / PDF report generation
├── requirements.txt
├── model/
│   ├── patchcore.py        feature extractor, coreset, scoring
│   ├── preprocess.py       image validation + preprocessing
│   ├── train.py            build memory bank, calibrate threshold, evaluate
│   ├── predict.py          load weights, infer, localise, annotate
│   └── weights/            <category>.pt and <category>_metrics.json
├── dataset/README.md       dataset download + layout
├── database/database.py    SQLite (inspection_history)
├── static/{css,js,uploads,results}
├── templates/index.html
├── reports/
└── tests/                  synthetic dataset generator + API tests
```

## 3. Windows setup (VS Code + PowerShell)

Requirements: Windows 10/11, **Python 3.10-3.13 (64-bit)** from python.org (tick
"Add python.exe to PATH"), VS Code, about 6 GB free disk. A GPU is optional.

```powershell
# 1. open the project folder in VS Code, then Terminal > New Terminal (PowerShell)
cd path\to\industrial-defect-detection

# 2. virtual environment
python -m venv .venv
# If activation is blocked:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 3. dependencies (CPU build of PyTorch; see pytorch.org for a CUDA command)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install flask numpy pillow opencv-python-headless scikit-learn reportlab
```

(`pip install -r requirements.txt` also works, with the default PyPI PyTorch build.)

### Dataset and training

Follow `dataset/README.md` to place MVTec AD in `dataset\mvtec_ad\`. Then:

```powershell
# one category (about 5-15 min on CPU; first run downloads ~270 MB of ImageNet weights)
python model\train.py --category bottle

# several or all categories
python model\train.py --category carpet
python model\train.py --all
```

Useful options: `--device cuda`, `--coreset-ratio 0.05` (faster, slightly less accurate),
`--batch-size 8` (less RAM). The script prints image AUROC, accuracy, precision,
recall, F1 and pixel AUROC, and saves them to `model\weights\<category>_metrics.json`.
Memory usage: roughly 1 to 4 GB RAM during feature extraction per category.

Weights are written to `model\weights\<category>.pt` automatically. To use weights
trained elsewhere, copy the `.pt` and `_metrics.json` files into `model\weights\`.

### Run

```powershell
python app.py
```

The SQLite database (`database\inspections.db`) is created automatically on start.
Open <http://127.0.0.1:5000> in a browser.

## 4. Using the application

1. Choose a **product category** (only categories with trained weights are listed).
2. Drag and drop or browse for a JPG/JPEG/PNG (max 10 MB). Preview appears.
3. Click **Analyze image**. Result card shows the status, score vs threshold,
   region count, original and annotated images. Download a PDF or CSV report.
4. The dashboard KPIs, charts, history table and model-evaluation table update
   from the database and metrics files. **Clear history** requires typing `RESET`.

## 5. API

All JSON responses use `{"success": bool, "data": ..., "error": {"code","message"} | null}`.

| Endpoint | Purpose |
|---|---|
| `POST /api/analyze` | multipart: `image`, `category` returns prediction, score, boxes, image URLs (201) |
| `GET /api/history?limit=&offset=` | stored inspections |
| `GET /api/stats` | counts, distributions, trend, model evaluation metrics |
| `GET /api/health` | backend, database, model availability |
| `GET /api/categories` | trained categories + their measured metrics |
| `POST /api/reset` | body `{"confirm":"RESET"}` required |
| `GET /api/report/<id>.pdf` / `.csv`, `/api/report/all.csv` | reports |

## 6. Testing

```powershell
# Pipeline smoke test WITHOUT MVTec (random backbone; results are meaningless)
python tests\make_synthetic_dataset.py
python model\train.py --category synthetic --data-root tests\synthetic_data --no-pretrained
python tests\test_api.py
```

Sample images for manual UI testing are in `tests\synthetic_data\samples\`. With
real MVTec weights, upload files from `dataset\mvtec_ad\<category>\test\...`
(e.g. `test\good\000.png` and `test\broken_large\000.png`). Delete the `synthetic`
weights afterwards (`model\weights\synthetic*`). The UI marks them "TEST ONLY".

## 7. Evaluation metrics: what they mean

- **Classification (image level)**: accuracy, precision, recall, F1, confusion matrix at
  the calibrated threshold; image AUROC is threshold-independent.
- **Localisation (pixel level)**: pixel AUROC of the anomaly map against ground-truth masks.
- Per-defect-type *detection rate* (fraction of that type flagged), not classification.

## 8. Limitations

- Anomaly detection, not defect-type classification (see Section 1).
- One model per product category; images of other products will be mis-scored.
- PatchCore assumes consistent imaging (pose, lighting) like MVTec; performance on
  your own images requires training on your own defect-free images.
- Thresholds are calibrated on a small held-out set of normal images, so the
  false-alarm rate can differ from the test-set figure. The UNCERTAIN band exists
  for that reason.
- CPU inference takes roughly 0.3-1 s per image; training is slower on CPU.
- Development testing of this code was done on a synthetic dataset only. It was **not**
  trained or benchmarked on MVTec AD in the authoring environment (no dataset access
  there). Run the training steps above to obtain real numbers.
