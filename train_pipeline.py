"""
train_pipeline.py
Production-grade BERT fine-tuning pipeline for AI Phishing Email Detection.
Uses native PyTorch and Hugging Face Transformers.
Includes stratified 70/10/20 train/val/test splitting, class-imbalance weighting,
learning rate scheduling with warmup, validation after each epoch, early stopping,
unseen test set evaluation, and complete metrics persistence.
"""

import os
import sys
import copy
import json
import argparse
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from backend.preprocessing import clean_email_text


class EmailDataset(Dataset):
    """PyTorch Dataset wrapping tokenized input tensors and labels."""
    def __init__(self, encodings: Dict[str, Any], labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'input_ids': torch.tensor(self.encodings['input_ids'][idx], dtype=torch.long),
            'attention_mask': torch.tensor(self.encodings['attention_mask'][idx], dtype=torch.long),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

    def __len__(self) -> int:
        return len(self.labels)


def load_and_adapt_dataset(
    csv_path: str = "data/Phishing_Email.csv",
    sample_size: int = None,
    random_state: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Auto-detects dataset columns, cleans text with retention-first processing,
    eliminates nulls and duplicates, and generates dataset distribution statistics.
    """
    if not os.path.exists(csv_path):
        alt_paths = [
            "data/phishing_email.csv",
            "data/phishing_legit_dataset_KD_10000.csv",
            "../data/Phishing_Email.csv"
        ]
        found = False
        for alt in alt_paths:
            if os.path.exists(alt):
                csv_path = alt
                found = True
                break
        if not found:
            raise FileNotFoundError(f"Dataset not found at '{csv_path}' or fallback locations.")

    print(f"[*] Loading dataset from: {csv_path}")
    df_raw = pd.read_csv(csv_path)
    total_raw_rows = len(df_raw)

    # Detect text and label columns
    text_col = None
    label_col = None

    for col in df_raw.columns:
        col_lower = col.strip().lower()
        if col_lower in ['email text', 'text', 'email_text', 'body', 'content']:
            text_col = col
        elif col_lower in ['email type', 'label', 'email_type', 'type', 'class', 'target']:
            label_col = col

    if not text_col or not label_col:
        raise ValueError(f"Could not auto-detect text/label columns. Present columns: {df_raw.columns.tolist()}")

    print(f"[*] Detected columns: text='{text_col}', label='{label_col}'")
    df = df_raw[[text_col, label_col]].copy()
    df.columns = ['text', 'label']

    # Remove null records
    null_count = int(df['text'].isna().sum() + df['label'].isna().sum())
    df = df.dropna(subset=['text', 'label']).copy()

    # Normalize labels: 0 = Legitimate, 1 = Phishing
    if df['label'].dtype == object or isinstance(df['label'].iloc[0], str):
        label_mapping = {
            'safe email': 0,
            'legitimate': 0,
            'legitimate email': 0,
            'ham': 0,
            '0': 0,
            'phishing email': 1,
            'phishing': 1,
            'spam': 1,
            '1': 1
        }
        df['label'] = df['label'].astype(str).str.strip().str.lower().map(label_mapping)
        df = df.dropna(subset=['label']).copy()
        df['label'] = df['label'].astype(int)
    else:
        df['label'] = df['label'].astype(int)

    # Retention-first cleaning: normalize whitespace, lowercase for uncased BERT
    df['text'] = df['text'].apply(clean_email_text)
    df = df[df['text'].str.len() > 5].copy()

    # Deduplication
    initial_valid = len(df)
    df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
    duplicates_removed = initial_valid - len(df)

    # Class distribution statistics
    counts = df['label'].value_counts().to_dict()
    legit_count = int(counts.get(0, 0))
    phish_count = int(counts.get(1, 0))
    total_clean = len(df)

    dataset_stats = {
        "dataset_source": csv_path,
        "total_raw_records": total_raw_rows,
        "null_records_removed": null_count,
        "duplicates_removed": int(duplicates_removed),
        "total_clean_records": total_clean,
        "legitimate_emails": legit_count,
        "phishing_emails": phish_count,
        "phishing_ratio": round(phish_count / max(1, total_clean), 4),
        "legitimate_ratio": round(legit_count / max(1, total_clean), 4)
    }

    print(f"[*] Dataset Statistics: Clean={total_clean} (Legit={legit_count}, Phishing={phish_count})")

    # Stratified subsampling if requested
    if sample_size and 0 < sample_size < total_clean:
        print(f"[*] Subsampling {sample_size} records using stratified sampling...")
        df, _ = train_test_split(
            df,
            train_size=sample_size,
            random_state=random_state,
            stratify=df['label']
        )
        df = df.reset_index(drop=True)
        sub_counts = df['label'].value_counts().to_dict()
        dataset_stats["sample_used"] = sample_size
        dataset_stats["sample_legitimate"] = int(sub_counts.get(0, 0))
        dataset_stats["sample_phishing"] = int(sub_counts.get(1, 0))

    return df, dataset_stats


def evaluate_dataloader(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    loss_fn: torch.nn.Module
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    """Evaluates model over a DataLoader and computes metrics."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = loss_fn(logits, labels)
            total_loss += loss.item() * len(labels)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / max(1, len(all_labels))
    all_preds_arr = np.array(all_preds)
    all_labels_arr = np.array(all_labels)

    acc = accuracy_score(all_labels_arr, all_preds_arr)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels_arr, all_preds_arr, average='binary', pos_label=1, zero_division=0
    )

    metrics = {
        'loss': float(avg_loss),
        'accuracy': float(acc),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1)
    }
    return avg_loss, metrics, all_preds_arr, all_labels_arr


def run_training_pipeline(
    data_path: str = "data/Phishing_Email.csv",
    sample_size: int = 1500,
    output_dir: str = "model/saved_bert_phishing",
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    weight_decay: float = 0.01,
    random_state: int = 42
):
    """
    Executes full fine-tuning pipeline with 70% Train, 10% Val, 20% Test split.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("data", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training Device: {device}")

    # 1. Load and prepare dataset
    df, dataset_stats = load_and_adapt_dataset(
        csv_path=data_path,
        sample_size=sample_size,
        random_state=random_state
    )

    # 2. Stratified 70% Train / 10% Val / 20% Test Split
    train_val_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=random_state,
        stratify=df['label']
    )
    # From 80% train_val, take 10% of total as val (10 / 80 = 0.125)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.125,
        random_state=random_state,
        stratify=train_val_df['label']
    )

    print(f"[*] Dataset Splits: Train={len(train_df)} (70%), Val={len(val_df)} (10%), Test={len(test_df)} (20%)")

    # 3. Class Weights for Class Imbalance
    train_labels = train_df['label'].values
    classes = np.unique(train_labels)
    class_weights_arr = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=train_labels
    )
    class_weights_tensor = torch.tensor(class_weights_arr, dtype=torch.float).to(device)
    print(f"[*] Class Weights: Legit={class_weights_arr[0]:.4f}, Phishing={class_weights_arr[1]:.4f}")

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)

    # 4. Tokenization
    print("[*] Loading BertTokenizer ('bert-base-uncased')...")
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    print(f"[*] Tokenizing text with max_length={max_length}...")
    train_enc = tokenizer(train_df['text'].tolist(), truncation=True, padding=True, max_length=max_length)
    val_enc = tokenizer(val_df['text'].tolist(), truncation=True, padding=True, max_length=max_length)
    test_enc = tokenizer(test_df['text'].tolist(), truncation=True, padding=True, max_length=max_length)

    train_loader = DataLoader(EmailDataset(train_enc, train_df['label'].tolist()), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(EmailDataset(val_enc, val_df['label'].tolist()), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(EmailDataset(test_enc, test_df['label'].tolist()), batch_size=batch_size, shuffle=False)

    # 5. Model Initialization
    print("[*] Initializing BertForSequenceClassification (num_labels=2)...")
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
    model.to(device)

    # 6. Optimizer and Linear Warmup Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_training_steps = len(train_loader) * epochs
    warmup_steps = int(0.1 * total_training_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps
    )

    # 7. Training Loop with Epoch Validation & Checkpointing
    print(f"\n[*] Starting BERT fine-tuning for {epochs} epochs ({total_training_steps} steps total)...")
    best_val_f1 = -1.0
    best_model_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = loss_fn(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * len(labels)
            total_samples += len(labels)

            if step % 20 == 0 or step == len(train_loader):
                curr_loss = running_loss / total_samples
                print(f"  [Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)}] Loss: {curr_loss:.4f}")

        # Epoch Validation
        val_loss, val_metrics, _, _ = evaluate_dataloader(model, val_loader, device, loss_fn)
        print(f"  [Validation] Loss: {val_loss:.4f} | Acc: {val_metrics['accuracy']:.4f} | "
              f"Prec: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f} | F1: {val_metrics['f1']:.4f}")

        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_model_state = copy.deepcopy(model.state_dict())
            print(f"  [+] Best model updated (Val F1: {best_val_f1:.4f})")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 8. Unseen Test Dataset Evaluation
    print("\n[*] Evaluating Best Model on UNSEEN 20% Test Dataset...")
    test_loss, test_metrics, y_pred, y_true = evaluate_dataloader(model, test_loader, device, loss_fn)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    p_per_class, r_per_class, f1_per_class, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    final_evaluation = {
        "accuracy": round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "specificity": round(specificity, 4),
        "test_loss": round(float(test_loss), 4),
        "confusion_matrix": [
            [tn, fp],
            [fn, tp]
        ],
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "class_breakdown": {
            "legitimate": {
                "precision": round(float(p_per_class[0]), 4),
                "recall": round(float(r_per_class[0]), 4),
                "f1": round(float(f1_per_class[0]), 4),
                "support": int((y_true == 0).sum())
            },
            "phishing": {
                "precision": round(float(p_per_class[1]), 4),
                "recall": round(float(r_per_class[1]), 4),
                "f1": round(float(f1_per_class[1]), 4),
                "support": int((y_true == 1).sum())
            }
        },
        "split_counts": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
            "total_evaluated": len(test_df)
        },
        "hyperparameters": {
            "model_name": "bert-base-uncased",
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "weight_decay": weight_decay
        }
    }

    print("\n================ FINAL TEST EVALUATION RESULTS ================")
    print(f"Accuracy:                {final_evaluation['accuracy'] * 100:.2f}%")
    print(f"Phishing Precision:      {final_evaluation['precision'] * 100:.2f}%")
    print(f"Phishing Recall:         {final_evaluation['recall'] * 100:.2f}%")
    print(f"F1-Score:                {final_evaluation['f1_score'] * 100:.2f}%")
    print(f"False Positive Rate:     {final_evaluation['false_positive_rate'] * 100:.2f}%")
    print(f"False Negative Rate:     {final_evaluation['false_negative_rate'] * 100:.2f}%")
    print(f"Specificity:             {final_evaluation['specificity'] * 100:.2f}%")
    print(f"Confusion Matrix [TN, FP / FN, TP]: {final_evaluation['confusion_matrix']}")
    print("=================================================================\n")

    # 9. Save Fine-Tuned Model, Tokenizer, and Metrics
    print(f"[*] Saving fine-tuned model and tokenizer to: {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    metrics_file = os.path.join(output_dir, "metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(final_evaluation, f, indent=4)
    print(f"[*] Saved test metrics to: {metrics_file}")

    dataset_stats_file = "data/dataset_stats.json"
    with open(dataset_stats_file, "w") as f:
        json.dump({**dataset_stats, "test_evaluation": final_evaluation}, f, indent=4)
    print(f"[*] Saved dataset statistics to: {dataset_stats_file}")

    print("[+] Training pipeline finished successfully.")
    return final_evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BERT model for Phishing Email Detection")
    parser.add_argument("--data_path", type=str, default="data/Phishing_Email.csv", help="Path to phishing email CSV")
    parser.add_argument("--sample_size", type=int, default=1500, help="Sample size for training (0 for entire dataset)")
    parser.add_argument("--output_dir", type=str, default="model/saved_bert_phishing", help="Output directory for saved model")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per device")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=128, help="Max sequence token length")
    args = parser.parse_args()

    sample = None if args.sample_size <= 0 else args.sample_size
    run_training_pipeline(
        data_path=args.data_path,
        sample_size=sample,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length
    )
