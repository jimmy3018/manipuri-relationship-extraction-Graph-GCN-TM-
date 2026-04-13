from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from graph_utils import MeredGraphConstructor, graph_to_tensors, load_mered
from rgcn_encoder import (
    GraphFeatureVocabBuilder,
    HeteroRGCNEncoder,
    build_text_vocab_from_graphs,
    encode_graph_for_rgcn,
)
from tm_features import collect_entity_infos, generate_candidate_pairs
from evaluation import evaluate_relations, print_relation_report


SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


@dataclass
class RelationLabelEncoder:
    stoi: Dict[str, int]
    itos: List[str]

    @classmethod
    def fit(cls, labels: List[str]) -> "RelationLabelEncoder":
        uniq = sorted(set(labels))
        return cls(stoi={x: i for i, x in enumerate(uniq)}, itos=uniq)

    def encode(self, labels: List[str]) -> torch.Tensor:
        return torch.tensor([self.stoi[x] for x in labels], dtype=torch.long)

    def decode(self, ids: List[int]) -> List[str]:
        return [self.itos[int(i)] for i in ids]


class RelationMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_labels: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_positive_pair_tensors_for_graph(graph, sample, node_embeddings):
    entity_infos = collect_entity_infos(graph, node_embeddings)
    raw_pairs = generate_candidate_pairs(
        graph,
        sample,
        entity_infos,
        max_span_distance=100,
        use_type_pruning=False,
        use_distance_pruning=False,
    )

    pair_vecs = []
    labels = []
    for head_idx, tail_idx, gold_relation in raw_pairs:
        if gold_relation == "NONE":
            continue
        head = entity_infos[head_idx]
        tail = entity_infos[tail_idx]
        pair_vec = torch.cat([head.pooled_embedding, tail.pooled_embedding], dim=-1)
        pair_vecs.append(pair_vec)
        labels.append(gold_relation)

    if pair_vecs:
        X = torch.stack(pair_vecs, dim=0)
    else:
        X = torch.empty(0, node_embeddings.size(-1) * 2)

    return X, labels


def collect_all_positive_labels(graphs, samples, graph_batches, encoder, text_vocab, feature_vocabs, device="cpu"):
    all_labels = []
    encoder.eval()
    with torch.no_grad():
        for graph, sample, graph_batch in zip(graphs, samples, graph_batches):
            encoded = encode_graph_for_rgcn(graph_batch, text_vocab, feature_vocabs, device=device)
            z = encoder(**encoded)
            _, labels = build_positive_pair_tensors_for_graph(graph, sample, z)
            all_labels.extend(labels)
    return all_labels


def compute_class_weights(labels: List[str], label_encoder: RelationLabelEncoder) -> torch.Tensor:
    counts = {k: 0 for k in label_encoder.itos}
    for lbl in labels:
        counts[lbl] += 1
    total = sum(counts.values())
    weights = []
    for lbl in label_encoder.itos:
        c = max(counts[lbl], 1)
        weights.append(total / c)
    weights = torch.tensor(weights, dtype=torch.float)
    weights = weights / weights.sum() * len(weights)
    return weights


def run_epoch(
    graphs,
    samples,
    graph_batches,
    encoder,
    classifier,
    label_encoder,
    optimizer,
    criterion,
    text_vocab,
    feature_vocabs,
    train: bool,
    device: str = "cpu",
):
    if train:
        encoder.train()
        classifier.train()
    else:
        encoder.eval()
        classifier.eval()

    total_loss = 0.0
    total_items = 0
    all_gold = []
    all_pred = []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for graph, sample, graph_batch in zip(graphs, samples, graph_batches):
            encoded = encode_graph_for_rgcn(graph_batch, text_vocab, feature_vocabs, device=device)
            z = encoder(**encoded)
            X_pairs, y_labels = build_positive_pair_tensors_for_graph(graph, sample, z)

            if X_pairs.size(0) == 0:
                continue

            y = label_encoder.encode(y_labels).to(device)
            X_pairs = X_pairs.to(device)

            logits = classifier(X_pairs)
            loss = criterion(logits, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            preds = logits.argmax(dim=-1).detach().cpu().tolist()
            gold = y.detach().cpu().tolist()

            total_loss += loss.item() * len(gold)
            total_items += len(gold)
            all_gold.extend(label_encoder.decode(gold))
            all_pred.extend(label_encoder.decode(preds))

    avg_loss = total_loss / max(total_items, 1)
    result = evaluate_relations(all_gold, all_pred, none_label="NONE", exclude_none_for_f1=False)
    return avg_loss, result


def save_artifacts(out_dir: str, encoder, classifier, label_encoder: RelationLabelEncoder):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), out / "rgcn_encoder_positive.pt")
    torch.save(classifier.state_dict(), out / "relation_head_positive.pt")
    with open(out / "relation_labels_positive.json", "w", encoding="utf-8") as f:
        json.dump(label_encoder.itos, f, ensure_ascii=False, indent=2)
    print(f"[RGCN+] Saved artifacts to: {out.resolve()}")


if __name__ == "__main__":
    data_path = "MERED_reduced_relations_v2.json"
    device = "cpu"

    samples = load_mered(data_path)
    constructor = MeredGraphConstructor()
    graphs = constructor.build_many(samples)
    graph_batches = [graph_to_tensors(g, constructor) for g in graphs]

    text_vocab = build_text_vocab_from_graphs(graphs)
    feature_vocabs = GraphFeatureVocabBuilder(graphs)

    encoder = HeteroRGCNEncoder(
        text_vocab_size=len(text_vocab),
        pos_vocab_size=len(feature_vocabs.pos_vocab),
        ner_vocab_size=len(feature_vocabs.ner_vocab),
        affix_role_vocab_size=len(feature_vocabs.affix_role_vocab),
        entity_type_vocab_size=len(feature_vocabs.entity_type_vocab),
        node_type_vocab_size=len(constructor.NODE_TYPES),
        num_relations=len(constructor.EDGE_TYPES),
        text_dim=100,
        pos_dim=16,
        ner_dim=16,
        affix_dim=16,
        entity_dim=16,
        node_type_dim=8,
        hidden_dim=128,
        output_dim=128,
        dropout=0.2,
    ).to(device)

    all_pair_labels = collect_all_positive_labels(graphs, samples, graph_batches, encoder, text_vocab, feature_vocabs, device=device)
    label_encoder = RelationLabelEncoder.fit(all_pair_labels)
    print(f"[RGCN+] Positive labels: {label_encoder.itos}")

    classifier = RelationMLP(input_dim=256, hidden_dim=128, num_labels=len(label_encoder.itos), dropout=0.2).to(device)

    idx = list(range(len(samples)))
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=SEED)

    train_graphs = [graphs[i] for i in train_idx]
    train_samples = [samples[i] for i in train_idx]
    train_batches = [graph_batches[i] for i in train_idx]

    val_graphs = [graphs[i] for i in val_idx]
    val_samples = [samples[i] for i in val_idx]
    val_batches = [graph_batches[i] for i in val_idx]

    class_weights = compute_class_weights(all_pair_labels, label_encoder).to(device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(classifier.parameters()), lr=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_f1 = -1.0
    best_state = None

    for epoch in range(1, 21):
        train_loss, train_result = run_epoch(
            train_graphs, train_samples, train_batches,
            encoder, classifier, label_encoder,
            optimizer, criterion, text_vocab, feature_vocabs, train=True, device=device
        )
        val_loss, val_result = run_epoch(
            val_graphs, val_samples, val_batches,
            encoder, classifier, label_encoder,
            optimizer, criterion, text_vocab, feature_vocabs, train=False, device=device
        )

        print(f"\\n[RGCN+] Epoch {epoch:02d}")
        print(f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f}")
        print(f"Train Micro F1: {train_result.micro_f1:.4f} | Val Micro F1: {val_result.micro_f1:.4f}")

        if val_result.micro_f1 > best_f1:
            best_f1 = val_result.micro_f1
            best_state = {
                "encoder": encoder.state_dict(),
                "classifier": classifier.state_dict(),
            }

    if best_state is not None:
        encoder.load_state_dict(best_state["encoder"])
        classifier.load_state_dict(best_state["classifier"])

    print("\\n[RGCN+] Final validation report")
    _, final_val_result = run_epoch(
        val_graphs, val_samples, val_batches,
        encoder, classifier, label_encoder,
        optimizer, criterion, text_vocab, feature_vocabs, train=False, device=device
    )
    print_relation_report(final_val_result)

    save_artifacts("rgcn_artifacts_positive", encoder, classifier, label_encoder)