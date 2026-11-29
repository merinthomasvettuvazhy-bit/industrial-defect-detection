"""End-to-end API tests using Flask's test client.

Requires at least one trained category in model/weights/ (e.g. the synthetic one
from tests/make_synthetic_dataset.py, or a real MVTec category).

    python tests/test_api.py
"""
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as app_module  # noqa: E402
import config  # noqa: E402

SAMPLES = ROOT / "tests" / "synthetic_data" / "samples"


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app_module.app.test_client()
        cats = cls.client.get("/api/categories").get_json()["data"]["categories"]
        if not cats:
            raise unittest.SkipTest("No trained model in model/weights/")
        cls.category = cats[0]["category"]
        cls.client.post("/api/reset", json={"confirm": "RESET"})

    def analyze(self, data, name="x.png", **kw):
        return self.client.post("/api/analyze", data={"image": (io.BytesIO(data), name),
                                                      "category": kw.get("category", self.category)},
                                content_type="multipart/form-data")

    def test_01_health(self):
        r = self.client.get("/api/health").get_json()
        self.assertTrue(r["success"]); self.assertTrue(r["data"]["model_loaded"])

    def test_02_empty_state(self):
        self.client.post("/api/reset", json={"confirm": "RESET"})
        h = self.client.get("/api/history").get_json()["data"]
        self.assertEqual(h["items"], [])
        s = self.client.get("/api/stats").get_json()["data"]
        self.assertEqual(s["total"], 0)
        self.assertEqual(self.client.get("/api/report/all.csv").status_code, 404)

    def test_03_analyze_valid(self):
        for name in ("sample_normal.png", "sample_scratch.png", "sample_blob.png"):
            p = SAMPLES / name
            if not p.exists():
                self.skipTest("run tests/make_synthetic_dataset.py first")
            r = self.analyze(p.read_bytes(), name)
            self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
            d = r.get_json()["data"]
            self.assertIn(d["status"], ("DEFECTIVE", "NON-DEFECTIVE", "UNCERTAIN"))
            self.assertEqual(d["defect_count"], len(d["boxes"]))
            self.assertTrue((config.BASE_DIR / d["annotated_url"].lstrip("/")).exists())
            print(f"  {name}: {d['status']} score={d['anomaly_score']} thr={d['threshold']} regions={d['defect_count']}")

    def test_04_invalid_inputs(self):
        self.assertEqual(self.client.post("/api/analyze", data={}).status_code, 400)
        self.assertEqual(self.analyze(b"hello", "a.txt").status_code, 415)
        self.assertEqual(self.analyze(b"not really an image", "a.png").status_code, 422)
        self.assertEqual(self.analyze(b"\x89PNG\r\n\x1a\n" + b"0" * 50, "b.png").status_code, 422)
        big = b"0" * (config.MAX_CONTENT_LENGTH + 10)
        self.assertEqual(self.analyze(big, "big.png").status_code, 413)
        r = self.analyze((SAMPLES / "sample_normal.png").read_bytes(), "a.png", category="nope")
        self.assertEqual(r.status_code, 400)

    def test_05_history_stats_reports(self):
        s = self.client.get("/api/stats").get_json()["data"]
        h = self.client.get("/api/history").get_json()["data"]
        self.assertEqual(s["total"], h["total"])
        self.assertEqual(s["total"], s["defective"] + s["non_defective"] + s["uncertain"])
        if not h["items"]:
            self.skipTest("no history")
        iid = h["items"][0]["inspection_id"]
        pdf = self.client.get(f"/api/report/{iid}.pdf")
        self.assertEqual(pdf.status_code, 200); self.assertTrue(pdf.data.startswith(b"%PDF"))
        self.assertEqual(self.client.get(f"/api/report/{iid}.csv").status_code, 200)
        self.assertEqual(self.client.get("/api/report/all.csv").status_code, 200)
        self.assertEqual(self.client.get("/api/report/99999.pdf").status_code, 404)

    def test_06_reset_requires_confirmation(self):
        self.assertEqual(self.client.post("/api/reset", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/reset", json={"confirm": "yes"}).status_code, 400)
        r = self.client.post("/api/reset", json={"confirm": "RESET"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get("/api/history").get_json()["data"]["total"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
