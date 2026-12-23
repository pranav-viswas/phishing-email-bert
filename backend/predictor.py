"""
ONNX Runtime inference engine for the fine-tuned phishing BERT model.
The deployment bundle uses the quantized ONNX artifact to avoid bundling PyTorch.
"""

import os
import shutil
import tempfile
import time
import urllib.request
from typing import Any, Dict, Optional

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from backend.preprocessing import clean_email_text, extract_risk_indicators


class PhishingPredictor:
    """Runs the project's fine-tuned BERT checkpoint through ONNX Runtime."""

    def __init__(self, model_path: Optional[str] = None):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = model_path or os.path.join(
            project_root, "model", "saved_bert_phishing"
        )
        self.device = "CPU"
        self.session = None
        self.tokenizer = None
        self.is_loaded = False
        self.load_error = None
        self._load_model()

    def _load_model(self) -> None:
        tokenizer_file = os.path.join(self.model_path, "tokenizer.json")
        cache_dir = os.path.join(tempfile.gettempdir(), "phishing-email-bert")
        os.makedirs(cache_dir, exist_ok=True)
        model_file = os.path.join(cache_dir, "model_quantized.onnx")
        model_url = os.environ.get(
            "MODEL_ONNX_URL",
            "https://github.com/pranav-viswas/phishing-email-bert/releases/download/phishing-bert-model-v1/model_quantized.onnx",
        )

        if not os.path.isfile(model_file) or os.path.getsize(model_file) < 20 * 1024 * 1024:
            temporary_file = model_file + ".part"
            last_error = None
            for attempt in range(3):
                try:
                    print(f"[*] Downloading quantized BERT model (attempt {attempt + 1}/3)...")
                    with urllib.request.urlopen(model_url, timeout=60) as response:
                        with open(temporary_file, "wb") as output:
                            shutil.copyfileobj(response, output, length=1024 * 1024)
                    if os.path.getsize(temporary_file) < 20 * 1024 * 1024:
                        raise RuntimeError("Downloaded model file is unexpectedly small.")
                    os.replace(temporary_file, model_file)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    try:
                        if os.path.exists(temporary_file):
                            os.remove(temporary_file)
                    except OSError:
                        pass
                    time.sleep(2 ** attempt)
            if last_error is not None:
                self.load_error = (
                    "The fine-tuned ONNX model could not be downloaded from the model release. "
                    f"Download error: {last_error}"
                )
                return

        if not os.path.isfile(tokenizer_file):
            self.load_error = (
                f"Tokenizer file not found: {tokenizer_file}. "
                "Include model/saved_bert_phishing/tokenizer.json in the deployment."
            )
            return

        try:
            self.session = ort.InferenceSession(
                model_file,
                providers=["CPUExecutionProvider"],
            )
            self.tokenizer = Tokenizer.from_file(tokenizer_file)
            self.tokenizer.enable_truncation(max_length=128)
            self.tokenizer.enable_padding(length=128)
            self.is_loaded = True
            self.load_error = None
            print(f"[+] Quantized fine-tuned BERT loaded from {model_file}")
        except Exception as exc:
            self.session = None
            self.tokenizer = None
            self.is_loaded = False
            self.load_error = f"Unable to load the fine-tuned BERT model: {exc}"
            print(f"[-] {self.load_error}")

    def predict(self, raw_email_text: str) -> Dict[str, Any]:
        if not self.is_loaded or self.session is None or self.tokenizer is None:
            raise RuntimeError(
                self.load_error or "The fine-tuned BERT model is not available."
            )

        cleaned_text = clean_email_text(raw_email_text)
        indicators = extract_risk_indicators(raw_email_text)
        encoded = self.tokenizer.encode(cleaned_text)

        available_inputs = {item.name for item in self.session.get_inputs()}
        feed = {}
        candidates = {
            "input_ids": np.asarray([encoded.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([encoded.type_ids], dtype=np.int64),
        }
        for name in available_inputs:
            if name in candidates:
                feed[name] = candidates[name]

        if "input_ids" not in feed:
            raise RuntimeError(
                "The ONNX model has an unsupported input signature: "
                + ", ".join(sorted(available_inputs))
            )

        outputs = self.session.run(None, feed)
        logits = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
        if logits.size < 2:
            raise RuntimeError("The ONNX model did not return two class logits.")

        logits -= np.max(logits)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities)
        legit_prob = float(probabilities[0])
        phishing_prob = float(probabilities[1])

        is_phishing = phishing_prob >= 0.50
        prediction_label = "Phishing Email" if is_phishing else "Legitimate Email"
        confidence_score = (phishing_prob if is_phishing else legit_prob) * 100.0

        if phishing_prob >= 0.70:
            risk_level = "HIGH"
        elif phishing_prob >= 0.35:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        explanation_parts = []
        if is_phishing:
            explanation_parts.append(
                f"Fine-tuned BERT detected phishing patterns with "
                f"{confidence_score:.1f}% confidence."
            )
            if indicators["warning_signs"]:
                explanation_parts.append(
                    "Key warning factors: "
                    + "; ".join(indicators["warning_signs"][:3])
                    + "."
                )
        else:
            explanation_parts.append(
                f"Fine-tuned BERT classified the email as legitimate with "
                f"{confidence_score:.1f}% confidence."
            )
            if indicators["warning_signs"]:
                explanation_parts.append(
                    "Secondary indicators were also found: "
                    + ", ".join(indicators["warning_signs"][:2])
                    + "."
                )
            else:
                explanation_parts.append(
                    "No critical structural phishing indicators were detected."
                )

        return {
            "prediction": prediction_label,
            "is_phishing": bool(is_phishing),
            "phishing_probability": round(phishing_prob, 4),
            "legitimate_probability": round(legit_prob, 4),
            "confidence_score": round(confidence_score, 2),
            "risk_level": risk_level,
            "risk_indicators": indicators,
            "warning_signs": indicators["warning_signs"],
            "explanation": " ".join(explanation_parts),
            "model": "Fine-tuned BERT (quantized ONNX Runtime)",
        }
