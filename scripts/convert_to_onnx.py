#!/usr/bin/env python3
"""Convert the existing fine-tuned BERT checkpoint to a compact ONNX artifact.

Usage:
  python scripts/convert_to_onnx.py

The script reads model/saved_bert_phishing/model.safetensors and writes
model/saved_bert_phishing/model_quantized.onnx. The original checkpoint is kept. Release publishing also bundles the exact evaluation and dataset statistics files.
"""

from pathlib import Path

import torch
from torch import nn
from transformers import BertForSequenceClassification
from onnxruntime.quantization import QuantType, quantize_dynamic


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model" / "saved_bert_phishing"
FLOAT_MODEL = MODEL_DIR / "model.onnx"
QUANT_MODEL = MODEL_DIR / "model_quantized.onnx"


class BertLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits


def main():
    weights = MODEL_DIR / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(
            f"Missing fine-tuned checkpoint: {weights}. "
            "Restore the original model.safetensors before conversion."
        )

    model = BertForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        use_safetensors=True,
    )
    model.eval()
    wrapper = BertLogits(model).eval()

    input_ids = torch.zeros((1, 128), dtype=torch.long)
    attention_mask = torch.ones((1, 128), dtype=torch.long)
    token_type_ids = torch.zeros((1, 128), dtype=torch.long)

    torch.onnx.export(
        wrapper,
        (input_ids, attention_mask, token_type_ids),
        str(FLOAT_MODEL),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch"},
            "attention_mask": {0: "batch"},
            "token_type_ids": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(FLOAT_MODEL),
        model_output=str(QUANT_MODEL),
        weight_type=QuantType.QInt8,
    )
    FLOAT_MODEL.unlink(missing_ok=True)
    print(f"Quantized ONNX model created: {QUANT_MODEL}")
    print(f"Size: {QUANT_MODEL.stat().st_size / (1024 ** 2):.1f} MiB")


if __name__ == "__main__":
    main()
