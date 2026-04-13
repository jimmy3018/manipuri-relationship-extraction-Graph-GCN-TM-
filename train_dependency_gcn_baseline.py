#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from baseline_common import (
    LabelEncoder,
    RelationExample,
    Vocab,
    load_mered_positive_examples,
    print_eval,
    set_seed,
    stratified_split,
)


def build_fallback_dep_edges(tokens: List[str]) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for i in range(len(tokens) - 1):
        edges.append((i, i + 1))
        edges.append((i + 1, i))
    if len(tokens) == 1:
        edges.append((0, 0))
    return edges


def sanitize_edges(dep_edges: List[Tuple[int, int]], seq_len: int) -> List[Tuple[int, int]]:
    clean: List[Tuple[int, int]] = []
    for edge in dep_edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            continue
        try:
            u = int(edge[0])
            v = int(edge[1])
        except Exception:
            continue
        if 0 <= u < seq_len and 0 <= v < seq_len:
            clean.append((u, v))

    if not clean:
        clean = build_fallback_dep_edges(["X"] * seq_len)

    # add self-loops for stability
    for i in range(seq_len):
        clean.append((i, i))

    return clean


class GCNDataset(Dataset):
    def __init__(self, examples: List[RelationExample], vocab: Vocab, label_encoder: LabelEncoder):
        self.examples = examples
        self.vocab = vocab
        self.label_encoder = label_encoder

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]

        token_ids = torch.tensor(self.vocab.encode(ex.tokens), dtype=torch.long)
        y = torch.tensor(self.label_encoder.label2id[ex.label], dtype=torch.long)

        dep_edges = ex.dep_edges if ex.dep_edges else build_fallback_dep_edges(ex.tokens)
        dep_edges = sanitize_edges(dep_edges, len(ex.tokens))
        edge_index = torch.tensor(dep_edges, dtype=torch.long).t().contiguous()

        return token_ids, edge_index, ex.head_span, ex.tail_span, y


def collate_fn(batch, pad_id: int):
    token_ids, edge_indices, head_spans, tail_spans, ys = zip(*batch)
    max_len = max(x.size(0) for x in token_ids)

    padded = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    for i, x in enumerate(token_ids):
        padded[i, : x.size(0)] = x

    return padded, edge_indices, head_spans, tail_spans, torch.stack(ys)


class SimpleGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        src, dst = edge_index

        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, x[src])

        deg = torch.zeros(n, device=x.device, dtype=torch.float)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        deg = deg.clamp(min=1.0).unsqueeze(-1)

        out = agg / deg
        out = self.linear(out)
        return out


class DependencyGCNClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_labels: int, emb_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gcn1 = SimpleGCNLayer(emb_dim, hidden_dim)
        self.gcn2 = SimpleGCNLayer(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)

    def pool_span(self, h: torch.Tensor, span: Tuple[int, int]) -> torch.Tensor:
        s, e = span
        n = h.size(0)

        if n == 0:
            raise ValueError("Empty hidden state sequence encountered in pool_span.")

        # clamp to valid range
        s = max(0, min(int(s), n - 1))
        e = max(0, min(int(e), n - 1))

        # handle reversed spans safely
        if s > e:
            s, e = e, s

        span_tensor = h[s : e + 1]

        if span_tensor.size(0) == 0:
            return h[s]

        return span_tensor.mean(dim=0)

    def forward_one(
        self,
        token_ids: torch.Tensor,
        edge_index: torch.Tensor,
        head_span: Tuple[int, int],
        tail_span: Tuple[int, int],
    ) -> torch.Tensor:
        x = self.emb(token_ids)  # [T, D]

        h = torch.relu(self.gcn1(x, edge_index))
        h = self.dropout(h)
        h = torch.relu(self.gcn2(h, edge_index))

        if torch.isnan(h).any():
            raise ValueError("NaN detected in node representations.")

        head = self.pool_span(h, head_span)
        tail = self.pool_span(h, tail_span)

        pair = torch.cat([head, tail], dim=-1)
        pair = self.dropout(pair)

        logits = self.fc(pair)

        if torch.isnan(logits).any():
            raise ValueError(
                f"NaN logits detected. head_span={head_span}, tail_span={tail_span}, "
                f"seq_len={token_ids.size(0)}"
            )

        return logits

    def forward_batch(self, tokens, edge_indices, head_spans, tail_spans):
        logits = []
        for i in range(tokens.size(0)):
            seq_len = int((tokens[i] != 0).sum().item())
            seq_len = max(seq_len, 1)

            logit = self.forward_one(
                tokens[i, :seq_len],
                edge_indices[i].to(tokens.device),
                head_spans[i],
                tail_spans[i],
            )
            logits.append(logit)

        return torch.stack(logits, dim=0)


def train():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    examples = load_mered_positive_examples("MERED_reduced_relations_v2.json")
    print(f"Loaded positive examples: {len(examples)}")

    train_ex, test_ex = stratified_split(examples, train_ratio=0.8, seed=42)
    print(f"Train examples: {len(train_ex)}")
    print(f"Test examples:  {len(test_ex)}")

    vocab = Vocab()
    vocab.build([x.tokens for x in train_ex])

    label_encoder = LabelEncoder()
    label_encoder.fit([x.label for x in examples])

    train_ds = GCNDataset(train_ex, vocab, label_encoder)
    test_ds = GCNDataset(test_ex, vocab, label_encoder)

    train_loader = DataLoader(
        train_ds,
        batch_size=16,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, vocab.pad_id),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=16,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, vocab.pad_id),
    )

    model = DependencyGCNClassifier(len(vocab), len(label_encoder)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(15):
        model.train()
        total_loss = 0.0
        bad_batches = 0

        for batch_idx, (tokens, edge_indices, head_spans, tail_spans, y) in enumerate(train_loader):
            tokens = tokens.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            try:
                logits = model.forward_batch(tokens, edge_indices, head_spans, tail_spans)

                if torch.isnan(logits).any():
                    print(f"[Epoch {epoch+1}] NaN in logits at batch {batch_idx}")
                    bad_batches += 1
                    continue

                loss = criterion(logits, y)

                if torch.isnan(loss):
                    print(f"[Epoch {epoch+1}] NaN loss at batch {batch_idx}")
                    print("head_spans:", head_spans)
                    print("tail_spans:", tail_spans)
                    bad_batches += 1
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                total_loss += loss.item()

            except Exception as e:
                print(f"[Epoch {epoch+1}] Error in batch {batch_idx}: {e}")
                print("head_spans:", head_spans)
                print("tail_spans:", tail_spans)
                bad_batches += 1
                continue

        denom = max(1, len(train_loader) - bad_batches)
        print(f"Epoch {epoch+1:02d} | loss={total_loss/denom:.4f} | skipped_batches={bad_batches}")

    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch_idx, (tokens, edge_indices, head_spans, tail_spans, y) in enumerate(test_loader):
            tokens = tokens.to(device)

            try:
                logits = model.forward_batch(tokens, edge_indices, head_spans, tail_spans)
                preds = logits.argmax(dim=-1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(y.tolist())
            except Exception as e:
                print(f"[EVAL] Error in batch {batch_idx}: {e}")
                continue

    print_eval(y_true, y_pred, label_encoder)


if __name__ == "__main__":
    train()