"""Flask application: REST API + dashboard for the Industrial Defect Detection System."""
from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, render_template, request
from PIL import Image
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import config
from database import database as db
from model.predict import DefectDetector, InferenceError, ModelUnavailableError
from model.preprocess import InvalidImageError
import reports

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("defect-app")

Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

db.init_db()
detector = DefectDetector()


# ---- response helpers -------------------------------------------------------
def ok(data=None, status=200):
    return jsonify({"success": True, "data": data, "error": None}), status


def fail(message, status=400, code="bad_request"):
    return jsonify({"success": False, "data": None, "error": {"code": code, "message": message}}), status


def rel(path: Path) -> str:
    return path.relative_to(config.BASE_DIR).as_posix()


def safe_unlink(rel_path: str) -> None:
    """Delete a stored file only if it is inside the uploads/results folders."""
    try:
        p = (config.BASE_DIR / rel_path).resolve()
        if p.parent in (config.UPLOAD_DIR.resolve(), config.RESULT_DIR.resolve()) and p.is_file():
            p.unlink()
    except OSError:
        pass


# ---- error handlers ---------------------------------------------------------
@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return fail(f"File is too large. Maximum size is {config.MAX_UPLOAD_MB} MB.", 413, "file_too_large")


@app.errorhandler(db.DatabaseError)
def db_error(exc):
    log.error("database error: %s", exc)
    return fail("A database error occurred. Please try again.", 500, "database_error")


@app.errorhandler(HTTPException)
def http_error(exc):
    if request.path.startswith("/api/"):
        return fail(exc.description, exc.code, exc.name.lower().replace(" ", "_"))
    return exc


@app.errorhandler(Exception)
def unexpected(exc):
    log.exception("unhandled error")
    return fail("Unexpected server error.", 500, "internal_error")


# ---- pages ------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html", project_name=config.PROJECT_NAME, max_mb=config.MAX_UPLOAD_MB)


# ---- API --------------------------------------------------------------------
@app.get("/api/health")
def health():
    h = detector.health()
    try:
        db.count_inspections()
        h["database"] = "ok"
    except db.DatabaseError:
        h["database"] = "error"
    h["status"] = "ok" if h["model_loaded"] and h["database"] == "ok" else "degraded"
    if not h["model_loaded"]:
        h["message"] = "No trained weights found in model/weights. Train a model first (see README)."
    return ok(h)


@app.get("/api/categories")
def categories():
    return ok({"categories": detector.category_info()})


@app.post("/api/analyze")
def analyze():
    if "image" not in request.files:
        return fail("No file was uploaded. Send the image in the 'image' form field.", 400, "missing_file")
    f = request.files["image"]
    if not f or not f.filename:
        return fail("No file selected.", 400, "missing_file")

    ext = Path(f.filename).suffix.lower().lstrip(".")
    if ext not in config.ALLOWED_EXTENSIONS:
        return fail("Unsupported file type. Please upload a JPG, JPEG or PNG image.", 415, "invalid_format")

    available = detector.available_categories()
    if not available:
        return fail("No trained model is available. Train one with model/train.py (see README).",
                    503, "model_unavailable")
    category = (request.form.get("category") or "").strip()
    if not category:
        if len(available) == 1:
            category = available[0]
        else:
            return fail("Select the product category to inspect.", 400, "missing_category")
    if category not in available:
        return fail(f"No trained model for category '{category}'.", 400, "unknown_category")

    uid = uuid.uuid4().hex[:12]
    stored = config.UPLOAD_DIR / f"{uid}.{ext}"
    annotated_path = config.RESULT_DIR / f"{uid}_annotated.png"
    try:
        f.save(stored)
        result = detector.predict(stored, category)
        cv2.imwrite(str(annotated_path), result.pop("annotated_bgr"))
    except InvalidImageError as exc:
        stored.unlink(missing_ok=True)
        return fail(str(exc), 422, "invalid_image")
    except ModelUnavailableError as exc:
        stored.unlink(missing_ok=True)
        return fail(str(exc), 503, "model_unavailable")
    except InferenceError as exc:
        stored.unlink(missing_ok=True)
        log.error("%s", exc)
        return fail("The model failed to process this image.", 500, "inference_failed")

    try:
        inspection_id = db.add_inspection(
            image_filename=os.path.basename(f.filename)[:200], stored_image_path=rel(stored),
            status=result["status"], product_category=category, defect_category=result["defect_category"],
            anomaly_score=result["anomaly_score"], threshold=result["threshold"],
            defect_count=result["defect_count"], annotated_image_path=rel(annotated_path),
            boxes=result["boxes"])
    except db.DatabaseError:
        stored.unlink(missing_ok=True)
        annotated_path.unlink(missing_ok=True)
        raise

    result.update({
        "inspection_id": inspection_id,
        "image_filename": os.path.basename(f.filename),
        "original_url": "/" + rel(stored),
        "annotated_url": "/" + rel(annotated_path),
    })
    return ok(result, 201)


@app.get("/api/history")
def history():
    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), 500)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return fail("limit and offset must be integers.", 400, "invalid_parameter")
    items = db.list_inspections(limit, offset)
    for it in items:
        it["original_url"] = "/" + it["stored_image_path"]
        it["annotated_url"] = "/" + it["annotated_image_path"]
    return ok({"items": items, "total": db.count_inspections()})


@app.get("/api/stats")
def stats():
    data = db.stats()
    data["model_evaluation"] = [c for c in detector.category_info() if c["evaluated"]]
    return ok(data)


@app.post("/api/reset")
def reset():
    body = request.get_json(silent=True) or {}
    if body.get("confirm") != "RESET":
        return fail('Reset requires explicit confirmation: send {"confirm": "RESET"}.', 400, "confirmation_required")
    paths = db.clear_all()
    for p in paths:
        safe_unlink(p)
    return ok({"message": "Inspection history cleared.", "deleted_records": len(paths) // 2})


@app.get("/api/report/<int:inspection_id>.<fmt>")
def report_one(inspection_id: int, fmt: str):
    rec = db.get_inspection(inspection_id)
    if not rec:
        return fail("Inspection not found.", 404, "not_found")
    if fmt == "pdf":
        try:
            data = reports.pdf_bytes(rec)
        except Exception:
            log.exception("PDF generation failed")
            return fail("Could not generate the PDF report.", 500, "report_failed")
        mime = "application/pdf"
    elif fmt == "csv":
        data, mime = reports.csv_bytes([rec]), "text/csv"
    else:
        return fail("Format must be pdf or csv.", 400, "invalid_format")
    return Response(data, mimetype=mime, headers={
        "Content-Disposition": f"attachment; filename=inspection_{inspection_id}.{fmt}"})


@app.get("/api/report/all.csv")
def report_all():
    records = db.all_inspections()
    if not records:
        return fail("There are no inspections to export.", 404, "empty_history")
    return Response(reports.csv_bytes(records), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=inspection_history.csv"})


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
