"""Central configuration for the Industrial Defect Detection System."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---- Paths ----------------------------------------------------------------
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
RESULT_DIR = BASE_DIR / "static" / "results"
REPORT_DIR = BASE_DIR / "reports"
WEIGHTS_DIR = BASE_DIR / "model" / "weights"
DATASET_DIR = BASE_DIR / "dataset" / "mvtec_ad"
DATABASE_PATH = BASE_DIR / "database" / "inspections.db"

# ---- Upload rules ---------------------------------------------------------
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_MB = 10
MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000  # reject absurdly large images (decompression bombs)
MIN_IMAGE_SIDE = 64

# ---- Model (PatchCore) ----------------------------------------------------
IMAGE_SIZE = 256               # all images are resized to IMAGE_SIZE x IMAGE_SIZE
BACKBONE = "wide_resnet50_2"   # torchvision ImageNet-pretrained backbone
FEATURE_LAYERS = ("layer2", "layer3")
FEATURE_DIM = 1024             # dimension after channel pooling
CORESET_RATIO = 0.10           # fraction of patch features kept in memory bank
NN_CHUNK = 4096                # query chunk size for nearest-neighbour search
HOLDOUT_FRACTION = 0.10        # of train/good images, held out to calibrate threshold
MIN_HOLDOUT = 5
THRESHOLD_STD_MULT = 3.0       # threshold = max(mean + k*std, max(holdout scores))
UNCERTAIN_MARGIN = 0.10        # +/-10 % around threshold => UNCERTAIN
MIN_REGION_FRACTION = 0.0005   # ignore connected regions smaller than this fraction of image
GAUSSIAN_SIGMA = 4
REGION_PEAK_FRACTION = 0.5     # defect regions = pixels above this fraction of the image's peak score

# ---- Flask ----------------------------------------------------------------
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "5000"))
DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"

PROJECT_NAME = "Industrial Defect Detection System"

for _d in (UPLOAD_DIR, RESULT_DIR, REPORT_DIR, WEIGHTS_DIR, DATABASE_PATH.parent):
    _d.mkdir(parents=True, exist_ok=True)
