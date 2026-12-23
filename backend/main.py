"""
backend/main.py
FastAPI application for AI Phishing Email Detection System.
Provides endpoints for inference, health telemetry, authentication, and authentic model statistics.
"""

import os
import json
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.predictor import PhishingPredictor

app = FastAPI(
    title="AI Phishing Email Detection API",
    description="Fine-tuned BERT-powered detection service for identifying phishing emails.",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = PhishingPredictor()

# Mount frontend directory for static assets
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class EmailAnalysisRequest(BaseModel):
    email_text: str = Field(..., min_length=1, description="Raw email text to analyze")


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, description="Username or security analyst ID")
    password: str = Field(..., min_length=1, description="Password")


# Demo users database for basic login module
DEMO_USERS = {
    "admin": {"password": "admin123", "name": "Security Administrator", "role": "SecOps Lead"},
    "analyst": {"password": "security2026", "name": "Pranav (Cyber Analyst)", "role": "Senior SOC Analyst"},
    "demo": {"password": "demo", "name": "Demo Evaluator", "role": "Security Evaluator"}
}


@app.get("/")
def serve_index():
    """Serves the frontend application."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "AI Phishing Email Detection System API is running. Open /api/health for status."}


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Returns real-time backend and model readiness status."""
    return {
        "status": "online",
        "model_loaded": predictor.is_loaded,
        "model_device": str(predictor.device),
        "model_available": predictor.is_loaded,
        "model_path": predictor.model_path,
        "load_error": predictor.load_error
    }


@app.post("/api/login")
def login(payload: LoginRequest) -> Dict[str, Any]:
    """Basic authentication endpoint for console access."""
    username = payload.username.strip().lower()
    password = payload.password.strip()

    if username in DEMO_USERS and DEMO_USERS[username]["password"] == password:
        user_info = DEMO_USERS[username]
        return {
            "success": True,
            "token": f"phishguard-auth-{username}-session",
            "user": {
                "username": username,
                "name": user_info["name"],
                "role": user_info["role"]
            }
        }
    
    # Allow fallback demo login for any non-empty username/password if user wants custom credentials
    if len(username) >= 3 and len(password) >= 4:
        return {
            "success": True,
            "token": f"phishguard-auth-{username}-session",
            "user": {
                "username": username,
                "name": username.title(),
                "role": "Security Analyst"
            }
        }

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid credentials. Try 'admin' / 'admin123' or use 1-Click Demo Login."
    )


@app.get("/api/model-self-test")
def model_self_test(scenario: str = "legitimate") -> Dict[str, Any]:
    """Runs a synthetic benign or phishing sample through the actual deployed model."""
    if not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=predictor.load_error or "Fine-tuned BERT model is not loaded.",
        )

    if scenario == "phishing":
        sample_email = (
            "Subject: URGENT: Account suspended - verification required\n\n"
            "Dear customer, we detected unauthorized activity. Your account is restricted. "
            "Verify your password immediately within 24 hours to prevent permanent closure. "
            "Sign in here: http://secure-paypal.verify-account.xyz/login"
        )
    elif scenario == "legitimate":
        sample_email = (
            "Subject: Team meeting notes\n\n"
            "Hello everyone, the weekly engineering meeting is scheduled for Thursday at 10 AM. "
            "Please review the shared agenda before the meeting. Regards, Operations Team."
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="scenario must be 'legitimate' or 'phishing'.",
        )

    result = predictor.predict(sample_email)
    return {
        "status": "ok",
        "model_loaded": True,
        "model": result.get("model", "Fine-tuned BERT"),
        "scenario": scenario,
        "prediction": result["prediction"],
        "is_phishing": result["is_phishing"],
        "confidence_score": result["confidence_score"],
        "phishing_probability": result["phishing_probability"],
        "risk_level": result["risk_level"],
        "explanation": result["explanation"],
    }


@app.post("/api/predict")
def predict_email(payload: EmailAnalysisRequest) -> Dict[str, Any]:
    """Analyzes email text and returns predictions with probability and indicators."""
    text = payload.email_text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email content cannot be empty."
        )

    if not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=predictor.load_error or "Trained BERT model is not loaded. Please train the model first."
        )

    try:
        return predictor.predict(text)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )


@app.get("/api/stats")
def get_model_stats() -> Dict[str, Any]:
    """
    Returns metrics produced by the same model release currently used for inference.
    The bundled JSON files are fallback data for local development only.
    """
    import urllib.error
    import urllib.request

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    release_base = os.environ.get(
        "MODEL_RELEASE_BASE_URL",
        "https://github.com/pranav-viswas/phishing-email-bert/releases/download/phishing-bert-model-v1",
    )

    def load_release_json(asset_name: str, fallback_path: str) -> tuple[Dict[str, Any], str]:
        url = f"{release_base.rstrip('/')}/{asset_name}"
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "PhishGuard-Model-Metrics/1.0"},
            )
            with urllib.request.urlopen(request, timeout=8) as response:
                return json.loads(response.read().decode("utf-8")), "published-model-release"
        except Exception as release_error:
            try:
                with open(fallback_path, "r", encoding="utf-8") as file:
                    return json.load(file), "bundled-fallback"
            except Exception:
                return {"error": f"Release metrics unavailable: {release_error}"}, "unavailable"

    metrics_fallback = os.path.join(
        project_root, "model", "saved_bert_phishing", "metrics.json"
    )
    stats_fallback = os.path.join(project_root, "data", "dataset_stats.json")

    metrics_data, metrics_source = load_release_json("metrics.json", metrics_fallback)
    dataset_stats, stats_source = load_release_json("dataset_stats.json", stats_fallback)

    return {
        "model_trained": predictor.is_loaded,
        "model_loaded": predictor.is_loaded,
        "dataset_statistics": dataset_stats,
        "evaluation_metrics": metrics_data,
        "metrics_source": metrics_source,
        "dataset_statistics_source": stats_source,
        "model_details": {
            "architecture": "BERT (bert-base-uncased)",
            "task": "Binary Sequence Classification",
            "inference_format": "Quantized ONNX Runtime",
            "classes": ["0: Legitimate", "1: Phishing"],
        },
    }


@app.get("/api/sample-emails")
def get_sample_emails():
    """Provides curated sample emails for testing both legitimate and phishing flows."""
    return [
        {
            "id": "phish_credential",
            "type": "phishing",
            "title": "Suspicious: PayPal Security Alert",
            "subject": "URGENT: Suspicious Account Activity - Verification Required",
            "body": "Dear Valued Customer,\n\nWe detected unauthorized access to your account from IP address 192.168.1.102 at 03:14 UTC.\n\nYour account has been temporarily restricted. To prevent permanent termination, you must verify your identity and update your password immediately by clicking the secure link below:\n\nhttp://paypal.com.account-verify.xyz/login?ref=security_update\n\nFailure to verify within 24 hours will result in permanent account suspension and freezing of remaining funds ($2,450.00).\n\nSecurity Department\nPayPal Global Services"
        },
        {
            "id": "phish_wire",
            "type": "phishing",
            "title": "Suspicious: Wire Transfer / Invoice Scam",
            "subject": "Overdue Invoice #INV-98231 - Immediate Wire Required",
            "body": "Attention Accounts Payable,\n\nPlease find attached the outstanding invoice #INV-98231 for recent server migration consulting ($14,850.00 USD).\n\nDue to an audit, our banking coordinates have changed. Do not transfer funds to the previous account. Please remit payment within 24 hours to the updated account coordinates detailed in invoice_98231.zip.\n\nDownload: http://secure-docs-cloud.click/download/invoice_98231.zip\n\nFailure to pay will incur an immediate 15% penalty fee and legal action.\n\nBest regards,\nFinancial Operations Team"
        },
        {
            "id": "legit_meeting",
            "type": "legitimate",
            "title": "Legitimate: Engineering Sprint Retrospective",
            "subject": "Sprint 42 Retrospective Notes and Action Items",
            "body": "Hi Team,\n\nThanks everyone for participating in today's Sprint 42 retrospective. Here is a summary of the key takeaways:\n\n1. The new CI/CD test runner reduced deployment time by 18%.\n2. API documentation updates are on track for next Tuesday's release.\n3. Marcus will lead the database index optimization task.\n\nYou can review the complete retro board and assign yourself action items on our team dashboard: https://github.com/company/project/wiki/Sprint-42-Retro\n\nLet me know if anything was missed!\n\nBest,\nSarah Jenkins\nEngineering Lead"
        },
        {
            "id": "legit_newsletter",
            "type": "legitimate",
            "title": "Legitimate: Python Software Foundation Update",
            "subject": "Python Software Foundation: Community Digest #184",
            "body": "Hello Pythonistas,\n\nWelcome to this month's PSF Community Digest! Here are this month's highlights:\n\n- Python 3.13 release candidate is now available for testing.\n- PyCon US registration is officially open with early bird discounts.\n- Grants program funded 14 open-source community workshops in Q3.\n\nRead the full digest on the official Python blog: https://pyfound.blogspot.com/2026/10/community-digest-184.html\n\nWarm regards,\nThe PSF Community Team"
        }
    ]
