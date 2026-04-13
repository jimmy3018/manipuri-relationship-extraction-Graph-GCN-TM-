#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from collections import Counter
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from baseline_common import (
    LabelEncoder,
    RelationExample,
    load_mered_positive_examples,
    set_seed,
    stratified_split,
)

MODEL_NAME = "xlm-roberta-base"


def format_text(ex: RelationExample) -> str:
    toks = ex.tokens[:]
    hs, he = ex.head_span
    ts, te = ex.tail_span
    marked = []
    for i, tok in enumerate(toks):
        if i == hs:
            marked.append("<H>")
        if i == ts:
            marked.append("<T>")
        marked.append(tok)
        if i == he:
            marked.append("</H>")
        if i == te:
            marked.append("</T>")
    return " ".join(marked)


class XLMRDataset(Dataset):
    def __init__(self, examples: List[RelationExample], tokenizer, label_encoder: LabelEncoder):
        self.examples = examples
        self.tokenizer = tokenizer
        self.label_encoder = label_encoder

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]
        text = format_text(ex)
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.label_encoder.label2id[ex.label], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


def train():
    set_seed(42)

    examples = load_mered_positive_examples("MERED_reduced_relations_v2.json")
    train_ex, test_ex = stratified_split(examples, train_ratio=0.8, seed=42)

    label_encoder = LabelEncoder()
    label_encoder.fit([x.label for x in examples])

    print("Train label distribution:")
    train_counts = Counter([x.label for x in train_ex])
    for k, v in sorted(train_counts.items()):
        print(f"{k:20s} {v}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    special_tokens = {"additional_special_tokens": ["<H>", "</H>", "<T>", "</T>"]}
    tokenizer.add_special_tokens(special_tokens)

    train_ds = XLMRDataset(train_ex, tokenizer, label_encoder)
    test_ds = XLMRDataset(test_ex, tokenizer, label_encoder)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_encoder),
        id2label={i: x for i, x in enumerate(label_encoder.id2label)},
        label2id=label_encoder.label2id,
    )
    model.resize_token_embeddings(len(tokenizer))

    label_ids = [label_encoder.label2id[x.label] for x in train_ex]
    counts = np.bincount(label_ids, minlength=len(label_encoder))
    class_weights = counts.sum() / np.maximum(counts, 1)
    class_weights = class_weights / class_weights.mean()
    class_weights = torch.tensor(class_weights, dtype=torch.float)

    args = TrainingArguments(
        output_dir="./xlmr_baseline_ckpt",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        num_train_epochs=8,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
        class_weights=class_weights,
    )

    trainer.train()

    outputs = trainer.predict(test_ds)
    y_pred = outputs.predictions.argmax(axis=-1).tolist()
    y_true = [label_encoder.label2id[x.label] for x in test_ex]

    print("\n[BASELINE EVALUATION]")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=label_encoder.id2label,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_encoder))))
    print("[CONFUSION MATRIX]")
    header = "gold\\pred".ljust(20) + " ".join(x[:10].rjust(10) for x in label_encoder.id2label)
    print(header)
    for i, row in enumerate(cm):
        line = label_encoder.id2label[i][:18].ljust(20) + " ".join(str(x).rjust(10) for x in row)
        print(line)


if __name__ == "__main__":
    train()