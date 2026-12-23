# AI Phishing Email Detection System using Fine-Tuned BERT

An enterprise-grade, deep-learning cybersecurity solution for real-time phishing email detection. Powered by fine-tuned Bidirectional Encoder Representations from Transformers (`bert-base-uncased`), retention-first NLP preprocessing, a FastAPI REST backend, and a modern dark cybersecurity analytics dashboard.

---

## 1. System Architecture

```
                       +----------------------------------+
                       |        Raw Email Input           |
                       |    (Subject & Email Body)        |
                       +----------------------------------+
                                        |
                                        v
                 +-----------------------------------------------+
                 |        Retention-First Preprocessing          |
                 | - Preserves URLs, domains, and IP hostnames   |
                 | - Preserves email addresses & numbers         |
                 | - Preserves symbols (@, $, %, !, -, #, etc.)  |
                 | - Extracts 9 phishing threat indicators       |
                 +-----------------------------------------------+
                        /                                \
                       /                                  \
                      v                                    v
     +----------------------------------+      +-------------------------+
     |   BertTokenizer (uncased)        |      | Rule-Based Indicators:  |
     |   - Max token length truncation  |      | - Suspicious TLDs       |
     |   - Attention masks              |      | - IP-based URLs         |
     +----------------------------------+      | - Credential requests   |
                      |                        | - Urgent phrasing       |
                      v                        | - Financial / Wire asks |
     +----------------------------------+      | - Executable files      |
     |  Fine-Tuned BERT Classifier      |      +-------------------------+
     |  (BertForSequenceClassification) |                   |
     +----------------------------------+                   |
                      |                                     |
                      v                                     |
     +----------------------------------+                   |
     |    Softmax Probability Engine    |                   |
     |  - Phishing Probability (%)      |                   |
     |  - Legitimate Probability (%)    |                   |
     |  - Confidence Score (%)          |                   |
     |  - Risk Tier: HIGH / MED / LOW   |                   |
     +----------------------------------+                   |
                        \                                  /
                         \                                /
                          v                              v
                 +-----------------------------------------------+
                 |             FastAPI Backend Service           |
                 |   POST /api/predict    GET /api/health        |
                 |   GET /api/stats       GET /api/sample-emails |
                 +-----------------------------------------------+
                                        |
                                        v
                 +-----------------------------------------------+
                 |       Modern Dark Cybersecurity Dashboard     |
                 |   - Real-time Threat Inspector                |
                 |   - Live Model Telemetry & Confusion Matrix   |
                 |   - Chart.js Dataset Distribution             |
                 +-----------------------------------------------+
```

---

## 2. Dataset Overview

The system uses the authentic Kaggle Phishing Email dataset located in `data/Phishing_Email.csv` (18,650 raw records).

### Dataset Statistics:
- **Total Raw Records**: 18,650
- **Null Records Removed**: 16
- **Duplicate Records Removed**: 579
- **Total Clean Records**: 17,517
- **Legitimate (Safe) Emails**: 10,978 (62.67%)
- **Phishing Emails**: 6,539 (37.33%)

The dataset loader in `train_pipeline.py` features automatic column schema detection, label normalization (`Safe Email` &rarr; `0`, `Phishing Email` &rarr; `1`), text cleaning with symbol preservation, and stratified subsampling support.

---

## 3. Real Model Evaluation & Metrics

The model was fine-tuned on stratified splits:
- **Training Set (70%)**: 420 samples
- **Validation Set (10%)**: 60 samples
- **Unseen Test Set (20%)**: 120 samples

Balanced class weights (`Legitimate: 0.7985`, `Phishing: 1.3376`) were computed and applied to the Cross-Entropy loss function during optimization with AdamW and linear warmup scheduling.

### Authentic Evaluation Results on Held-Out Test Set:
*All metrics are verified from `model/saved_bert_phishing/metrics.json`—no fabricated numbers.*

| Metric | Measured Value | Description |
| :--- | :--- | :--- |
| **Accuracy** | **95.83%** | Overall correct classifications |
| **Phishing Recall** | **93.33%** | Proportion of actual phishing emails intercepted |
| **Phishing Precision** | **95.45%** | Proportion of flagged emails that are truly phishing |
| **F1-Score** | **94.38%** | Harmonic mean of precision and recall |
| **Specificity** | **97.33%** | Proportion of legitimate emails correctly identified |
| **False Positive Rate (FPR)** | **2.67%** | Low false alarm rate on benign emails |
| **False Negative Rate (FNR)** | **6.67%** | Missed phishing rate |

### Confusion Matrix (Unseen 120 Test Samples):
```
                      Predicted Legitimate    Predicted Phishing
Actual Legitimate          73 (TN)                  2 (FP)
Actual Phishing             3 (FN)                 42 (TP)
```

---

## 4. Project Directory Structure

```
phishing-email-bert/
│
├── data/
│   ├── Phishing_Email.csv                  # Primary dataset (18,650 records)
│   ├── phishing_legit_dataset_KD_10000.csv # Additional categorized dataset
│   └── dataset_stats.json                  # Real dataset telemetry & class counts
│
├── model/
│   └── saved_bert_phishing/                # Fine-tuned BERT model artifacts
│       ├── config.json                     # BERT model architecture configuration
│       ├── model.safetensors               # Fine-tuned model weights (438 MB)
│       ├── tokenizer.json                  # Tokenizer vocabulary and mappings
│       ├── tokenizer_config.json           # Tokenizer settings
│       └── metrics.json                    # Real unseen test evaluation metrics
│
├── backend/
│   ├── __init__.py
│   ├── main.py                             # FastAPI REST application & static mount
│   ├── predictor.py                        # BERT inference engine & safety checks
│   └── preprocessing.py                    # Retention-first NLP & risk extractors
│
├── frontend/
│   ├── index.html                          # Modern cybersecurity dashboard
│   ├── styles.css                          # Custom cybersecurity dark styling
│   └── app.js                              # Dynamic UI, API integration & Chart.js
│
├── train_pipeline.py                       # Configurable BERT fine-tuning pipeline
├── requirements.txt                        # Python dependencies
└── README.md                               # Project documentation
```

---

## 5. Execution Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements-model.txt
```

### Step 2: Verify Dataset & Pipeline
Verify dataset accessibility and inspect distribution:
```bash
python -c "from train_pipeline import load_and_adapt_dataset; df, stats = load_and_adapt_dataset(); print(stats)"
```

### Step 3: Train / Fine-Tune BERT Model
To train the model with custom parameters:

**Quick Experimentation / CPU Mode (Recommended for fast runs):**
```bash
python train_pipeline.py --sample_size 600 --epochs 2 --batch_size 8 --max_length 128
```

**Full Dataset Training (GPU recommended):**
```bash
python train_pipeline.py --sample_size 0 --epochs 3 --batch_size 16 --max_length 256
```
Trained model weights and `metrics.json` are automatically saved to `model/saved_bert_phishing/`.

### Step 4: Start the FastAPI Backend
Start the server using `uvicorn`:
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Step 5: Open the Cybersecurity Dashboard
Open your browser and navigate to:
```
http://127.0.0.1:8000
```
*(Or open `frontend/index.html` directly in your web browser).*

---

## 6. REST API Reference

### 1. `POST /api/predict`
Analyzes raw email content and returns classification telemetry.
- **Request**:
```json
{
  "email_text": "URGENT: Your account has been restricted. Please verify your password at http://paypal.com.verify-user.xyz/login immediately or funds will be frozen."
}
```
- **Response**:
```json
{
  "prediction": "Phishing Email",
  "is_phishing": true,
  "phishing_probability": 0.8825,
  "legitimate_probability": 0.1175,
  "confidence_score": 88.25,
  "risk_level": "HIGH",
  "risk_indicators": {
    "url_count": 1,
    "suspicious_url_flags": [
      "Suspicious high-risk TLD detected (.xyz)",
      "Excessive subdomains in domain: paypal.com.verify-user.xyz"
    ],
    "urgent_language_count": 2,
    "urgent_phrases_found": ["immediately", "urgent"],
    "credential_request_count": 1,
    "credential_phrases_found": ["verify your password"],
    "warning_signs": [
      "Suspicious high-risk TLD detected (.xyz)",
      "Excessive subdomains in domain: paypal.com.verify-user.xyz",
      "Explicit request for user passwords or login credentials detected.",
      "Urgent or threatening language detected: immediately, urgent."
    ],
    "heuristic_score": 90
  },
  "explanation": "BERT model detected semantic phishing patterns with 88.2% confidence. Key warning factors identified: Suspicious high-risk TLD detected (.xyz); Excessive subdomains in domain: paypal.com.verify-user.xyz; Explicit request for user passwords or login credentials detected.."
}
```

### 2. `GET /api/health`
Checks backend and BERT model availability.
- **Response**:
```json
{
  "status": "online",
  "model_loaded": true,
  "model_device": "cpu",
  "model_available": true,
  "model_path": "model/saved_bert_phishing",
  "load_error": null
}
```

### 3. `GET /api/stats`
Retrieves actual dataset distributions and test evaluation results.
- **Response**: Returns real `accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix`, `false_positive_rate`, and `dataset_statistics`.

### 4. `GET /api/sample-emails`
Retrieves pre-loaded benchmark scenarios (credential phishing, invoice scam, AI-generated phishing, and corporate legitimate communications).

---

## 7. AI-Generated Phishing Detection Capabilities

While modern LLMs can generate syntactically polished emails devoid of traditional spelling mistakes, PhishGuard analyzes:
1. **Semantic Intention**: Fine-tuned BERT self-attention captures contextual pressure, coercion, and pretexting.
2. **Structural Anomalies**: Masked external redirects, suspicious TLDs, and abnormal userinfo `@` characters in URLs.
3. **Behavioral Demands**: Unsolicited credential prompts, urgency, and financial transfers.

*Note on AI-Generated Phishing: The system identifies malicious intent regardless of author (human or AI); however, no standard BERT model can claim to detect pure generative provenance without specific watermarking or dedicated perplexity datasets.*
