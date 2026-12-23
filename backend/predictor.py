"""
backend/predictor.py
Inference engine for AI Phishing Email Detection using fine-tuned BERT.
Handles model loading, safety checks, probability calculation, risk categorization,
and risk indicator integration.
"""

import os
from typing import Dict, Any, Optional
from backend.preprocessing import clean_email_text, extract_risk_indicators


class PhishingPredictor:
    """Predictor class for evaluating email phishing risks using fine-tuned BERT."""
    
    def __init__(self, model_path: Optional[str] = None):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = model_path or os.path.join(project_root, "model", "saved_bert_phishing")
        self.torch = None
        self.device = "cpu"
        self.tokenizer = None
        self.model = None
        self.is_loaded: bool = False
        self.load_error: Optional[str] = None

        self._load_model()

    def _load_model(self):
        """Attempts to load the trained model artifacts from model_path."""
        if not os.path.exists(self.model_path):
            self.is_loaded = False
            self.load_error = (
                f"Model directory '{self.model_path}' not found. "
                "Please run `python train_pipeline.py` to train and save the fine-tuned BERT model."
            )
            return

        # Check required files: config.json and (model.safetensors or pytorch_model.bin)
        config_path = os.path.join(self.model_path, "config.json")
        weights_exist = any(
            os.path.exists(os.path.join(self.model_path, fname))
            for fname in ["model.safetensors", "pytorch_model.bin"]
        )

        if not os.path.exists(config_path) or not weights_exist:
            self.is_loaded = False
            self.load_error = (
                f"Model artifacts missing in '{self.model_path}'. "
                "Ensure training has completed and generated weights files."
            )
            return

        try:
            import torch
            from transformers import BertTokenizer, BertForSequenceClassification
            self.torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"[*] Loading fine-tuned BERT model from {self.model_path} onto {self.device}...")
            self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            self.load_error = None
            print("[+] Fine-tuned BERT model loaded successfully.")
        except Exception as e:
            self.is_loaded = False
            self.load_error = f"Error loading model from '{self.model_path}': {str(e)}"
            print(f"[-] {self.load_error}")

    def predict(self, raw_email_text: str) -> Dict[str, Any]:
        """
        Analyzes an email using the fine-tuned BERT model and rule-based risk extractors.
        Returns comprehensive detection telemetry.
        """
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError(
                self.load_error or "Trained BERT model is not loaded. Please train the model first."
            )

        cleaned_text = clean_email_text(raw_email_text)
        indicators = extract_risk_indicators(raw_email_text)

        # Tokenize with retention-first text
        inputs = self.tokenizer(
            cleaned_text,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        ).to(self.device)

        with self.torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = self.torch.softmax(logits, dim=1).squeeze().tolist()

        if isinstance(probabilities, list) and len(probabilities) >= 2:
            legit_prob = float(probabilities[0])
            phishing_prob = float(probabilities[1])
        else:
            phishing_prob = float(probabilities)
            legit_prob = 1.0 - phishing_prob

        is_phishing = phishing_prob >= 0.50
        prediction_label = "Phishing Email" if is_phishing else "Legitimate Email"
        confidence_score = (phishing_prob if is_phishing else legit_prob) * 100.0

        # Risk tiering
        if phishing_prob >= 0.70:
            risk_level = "HIGH"
        elif phishing_prob >= 0.35:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # Generate contextual explanation
        explanation_parts = []
        if is_phishing:
            explanation_parts.append(
                f"BERT model detected semantic phishing patterns with {confidence_score:.1f}% confidence."
            )
            if indicators["warning_signs"]:
                explanation_parts.append(
                    "Key warning factors identified: " + "; ".join(indicators["warning_signs"][:3]) + "."
                )
        else:
            explanation_parts.append(
                f"BERT model classified email as legitimate with {confidence_score:.1f}% confidence."
            )
            if indicators["warning_signs"]:
                explanation_parts.append(
                    f"Notice: Email contains {len(indicators['warning_signs'])} secondary indicators "
                    f"({', '.join(indicators['warning_signs'][:2])}), but linguistic context is benign."
                )
            else:
                explanation_parts.append("No critical phishing signatures or anomalous patterns detected.")

        explanation = " ".join(explanation_parts)

        return {
            "prediction": prediction_label,
            "is_phishing": bool(is_phishing),
            "phishing_probability": round(phishing_prob, 4),
            "legitimate_probability": round(legit_prob, 4),
            "confidence_score": round(confidence_score, 2),
            "risk_level": risk_level,
            "risk_indicators": indicators,
            "warning_signs": indicators["warning_signs"],
            "explanation": explanation
        }
