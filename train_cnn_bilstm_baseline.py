#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from baseline_common import (
    Vocab,
    LabelEncoder,
    RelationExample,
    load_mered_positive_examples,
    mark_entities,
    print_eval,
    set_seed,
    stratified_split,
)


class CNNSampleDataset(Dataset):
    def __init__(self, examples: List[RelationExample], vocab: Vocab, label_encoder: LabelEncoder):
        self.examples = examples
        self.vocab = vocab
        self.label_encoder = label_encoder

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]
        seq = mark_entities(ex.tokens, ex.head_span, ex.tail_span)
        ids = self.vocab.encode(seq)
        y = self.label_encoder.label2id[ex.label]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def collate_fn(batch, pad_id: int):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    max_len = max(len(x) for x in xs)
    padded = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    for i, x in enumerate(xs):
        padded[i, : len(x)] = x
    return padded, lengths, torch.stack(ys)


class CNNBiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_labels: int, emb_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv3 = nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(emb_dim, emb_dim, kernel_size=5, padding=2)
        self.lstm = nn.LSTM(
            emb_dim * 2,
            hidden_dim,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.emb(x)                      # [B, T, D]
        conv_in = emb.transpose(1, 2)         # [B, D, T]
        c3 = torch.relu(self.conv3(conv_in)).transpose(1, 2)
        c5 = torch.relu(self.conv5(conv_in)).transpose(1, 2)
        feat = torch.cat([c3, c5], dim=-1)[:, :, : emb.size(-1) * 2]

        packed = nn.utils.rnn.pack_padded_sequence(
            feat, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.lstm(packed)
        rep = torch.cat([h[-2], h[-1]], dim=-1)
        rep = self.dropout(rep)
        return self.fc(rep)


def train():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    examples = load_mered_positive_examples("MERED_reduced_relations_v2.json")
    train_ex, test_ex = stratified_split(examples, train_ratio=0.8, seed=42)

    train_text = [mark_entities(x.tokens, x.head_span, x.tail_span) for x in train_ex]
    vocab = Vocab()
    vocab.build(train_text)

    label_encoder = LabelEncoder()
    label_encoder.fit([x.label for x in examples])

    train_ds = CNNSampleDataset(train_ex, vocab, label_encoder)
    test_ds = CNNSampleDataset(test_ex, vocab, label_encoder)

    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, collate_fn=lambda b: collate_fn(b, vocab.pad_id)
    )
    test_loader = DataLoader(
        test_ds, batch_size=64, shuffle=False, collate_fn=lambda b: collate_fn(b, vocab.pad_id)
    )

    model = CNNBiLSTMClassifier(len(vocab), len(label_encoder)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(15):
        model.train()
        total_loss = 0.0
        for x, lengths, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1:02d} | loss={total_loss/len(train_loader):.4f}")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, lengths, y in test_loader:
            x, lengths = x.to(device), lengths.to(device)
            logits = model(x, lengths)
            preds = logits.argmax(dim=-1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(y.tolist())

    print_eval(y_true, y_pred, label_encoder)


if __name__ == "__main__":
    train()