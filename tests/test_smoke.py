import unittest
from fastapi.testclient import TestClient
import main
from backend.main import predictor


class ApplicationSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)

    def test_homepage_serves_dashboard(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers.get("content-type", ""))

    def test_health_endpoint_does_not_crash_without_optional_model_weights(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "online")

    def test_demo_login(self):
        response = self.client.post(
            "/api/login",
            json={"username": "admin", "password": "admin123"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])
        self.assertIn("token", response.json())

    def test_stats_endpoint_serves_committed_metrics(self):
        response = self.client.get("/api/stats")
        self.assertEqual(response.status_code, 200)
        self.assertIn("evaluation_metrics", response.json())

    def test_sample_emails_endpoint(self):
        response = self.client.get("/api/sample-emails")
        self.assertEqual(response.status_code, 200)
        self.assertGreaterEqual(len(response.json()), 1)

    def test_model_self_test_reports_ready_or_explicitly_unavailable(self):
        response = self.client.get("/api/model-self-test")
        self.assertIn(response.status_code, (200, 503))
        if response.status_code == 200:
            self.assertTrue(response.json()["model_loaded"])
            self.assertIn(response.json()["prediction"], ("Phishing Email", "Legitimate Email"))

    def test_real_prediction_endpoint_when_model_is_available(self):
        if not predictor.is_loaded:
            self.skipTest("The public model release is unavailable in this test environment.")
        response = self.client.post(
            "/api/predict",
            json={
                "email_text": (
                    "URGENT: Your account is suspended. Verify your password immediately "
                    "within 24 hours at http://secure-account-check.xyz/login"
                )
            },
        )
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn(result["prediction"], ("Phishing Email", "Legitimate Email"))
        self.assertGreaterEqual(result["phishing_probability"], 0)
        self.assertLessEqual(result["phishing_probability"], 1)
        self.assertEqual(result["model"], "Fine-tuned BERT (quantized ONNX Runtime)")


if __name__ == "__main__":
    unittest.main()
