#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


class LabelEncoder:
    def __init__(self) -> None:
        self.label2id: Dict[str, int] = {}
        self.id2label: List[str] = []

    def fit(self, labels: List[str]) -> None:
        uniq = sorted(set(labels))
        self.id2label = uniq
        self.label2id = {x: i for i, x in enumerate(uniq)}

    def transform(self, labels: List[str]) -> List[int]:
        return [self.label2id[x] for x in labels]

    def inverse_transform(self, ids: List[int]) -> List[str]:
        return [self.id2label[i] for i in ids]

    def __len__(self) -> int:
        return len(self.id2label)


class Vocab:
    def __init__(self, specials: Optional[List[str]] = None) -> None:
        specials = specials or ["<PAD>", "<UNK>"]
        self.itos: List[str] = []
        self.stoi: Dict[str, int] = {}
        for s in specials:
            self.add(s)

    def add(self, token: str) -> int:
        token = normalize_text(token)
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)
        return self.stoi[token]

    def build(self, sequences: List[List[str]]) -> None:
        for seq in sequences:
            for tok in seq:
                self.add(tok)

    def encode(self, sequence: List[str]) -> List[int]:
        unk = self.stoi["<UNK>"]
        return [self.stoi.get(normalize_text(tok), unk) for tok in sequence]

    @property
    def pad_id(self) -> int:
        return self.stoi["<PAD>"]

    def __len__(self) -> int:
        return len(self.itos)


@dataclass
class RelationExample:
    sentence_id: str
    tokens: List[str]
    head_text: str
    tail_text: str
    head_type: str
    tail_type: str
    head_span: Tuple[int, int]
    tail_span: Tuple[int, int]
    label: str
    dep_edges: Optional[List[Tuple[int, int]]] = None


def load_mered_positive_examples(path: str | Path) -> List[RelationExample]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "instances" in data:
        data = data["instances"]

    examples: List[RelationExample] = []

    for i, sample in enumerate(data):
        tokens = [normalize_text(x) for x in sample.get("tokens", [])]
        entities = sample.get("entities", [])
        relations = sample.get("relations", [])
        sentence_id = sample.get("sentence_id", f"MERED_{i}")

        text_to_entities: Dict[str, List[dict]] = {}
        for ent in entities:
            ent_text = normalize_text(ent.get("text"))
            text_to_entities.setdefault(ent_text, []).append(ent)

        for rel in relations:
            label = normalize_text(rel.get("relation"))
            if not label or label == "NONE":
                continue

            head_text = normalize_text(rel.get("head"))
            tail_text = normalize_text(rel.get("tail"))

            head_candidates = text_to_entities.get(head_text, [])
            tail_candidates = text_to_entities.get(tail_text, [])
            if not head_candidates or not tail_candidates:
                continue

            head_ent = head_candidates[0]
            tail_ent = tail_candidates[0]

            examples.append(
                RelationExample(
                    sentence_id=sentence_id,
                    tokens=tokens,
                    head_text=head_text,
                    tail_text=tail_text,
                    head_type=normalize_text(head_ent.get("type", "UNK")),
                    tail_type=normalize_text(tail_ent.get("type", "UNK")),
                    head_span=(int(head_ent["start"]), int(head_ent["end"])),
                    tail_span=(int(tail_ent["start"]), int(tail_ent["end"])),
                    label=label,
                    dep_edges=sample.get("dependency_edges"),
                )
            )

    return examples


def stratified_split(
    examples: List[RelationExample],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Tuple[List[RelationExample], List[RelationExample]]:
    rng = random.Random(seed)
    by_label: Dict[str, List[RelationExample]] = {}
    for ex in examples:
        by_label.setdefault(ex.label, []).append(ex)

    train, test = [], []
    for label, group in by_label.items():
        rng.shuffle(group)
        split = max(1, int(len(group) * train_ratio))
        if split >= len(group) and len(group) > 1:
            split = len(group) - 1
        train.extend(group[:split])
        test.extend(group[split:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def mark_entities(tokens: List[str], head_span: Tuple[int, int], tail_span: Tuple[int, int]) -> List[str]:
    out = []
    hs, he = head_span
    ts, te = tail_span

    for i, tok in enumerate(tokens):
        if i == hs:
            out.append("<H>")
        if i == ts:
            out.append("<T>")
        out.append(tok)
        if i == he:
            out.append("</H>")
        if i == te:
            out.append("</T>")
    return out


def print_eval(y_true: List[int], y_pred: List[int], label_encoder: LabelEncoder) -> None:
    labels = list(range(len(label_encoder)))
    target_names = label_encoder.id2label

    print("\n[BASELINE EVALUATION]")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=target_names,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print("[CONFUSION MATRIX]")
    header = "gold\\pred".ljust(20) + " ".join(x[:10].rjust(10) for x in target_names)
    print(header)
    for i, row in enumerate(cm):
        line = target_names[i][:18].ljust(20) + " ".join(str(x).rjust(10) for x in row)
        print(line)