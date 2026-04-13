#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from graph_utils import MeredGraphConstructor, graph_to_tensors, load_mered
from rgcn_encoder import (
    GraphFeatureVocabBuilder,
    HeteroRGCNEncoder,
    build_text_vocab_from_graphs,
    encode_graph_for_rgcn,
)
from tm_features import build_candidate_pairs_with_features
from evaluation import (
    confusion_matrix_from_labels,
    evaluate_relations,
    print_confusion_matrix,
    print_relation_report,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SimpleLabelEncoder:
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


@dataclass
class PairInstance:
    pair_embedding: torch.Tensor
    label: str
    sentence_id: str
    head_text: str
    tail_text: str


class PairDataset(Dataset):
    def __init__(self, instances: List[PairInstance], label_encoder: SimpleLabelEncoder) -> None:
        self.instances = instances
        self.label_encoder = label_encoder

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int):
        item = self.instances[idx]
        x = item.pair_embedding.float()
        y = self.label_encoder.label2id[item.label]
        return x, torch.tensor(y, dtype=torch.long)


class NeuralPairClassifier(nn.Module):
    def __init__(self, input_dim: int, num_labels: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_constructor(
    use_morphology: bool = True,
    use_graph_structure: bool = True,
    use_entity_nodes: bool = True,
):
    class AblationGraphConstructor(MeredGraphConstructor):
        def build_graph(self, sample: dict):
            sentence_id = sample["sentence_id"]
            sentence_text = sample.get("sentence_text", "")
            tokens = sample["tokens"]
            morph = sample["morphological_segmentation"]
            pos_tags = sample["pos_tags"]
            ner_tags = sample["ner_tags"]
            entities = sample.get("entities", [])

            morpheme_role_map = {}
            for item in sample.get("morpheme_roles", []):
                if isinstance(item, dict):
                    morpheme = str(item.get("morpheme", "")).strip()
                    role = str(item.get("role", "UNK")).strip() or "UNK"
                    if morpheme:
                        morpheme_role_map[morpheme] = role

            from graph_utils import HeteroGraph
            graph = HeteroGraph(sentence_id=sentence_id, sentence_text=sentence_text)

            root_node_ids: List[int] = []

            for token_idx, token in enumerate(tokens):
                segs = morph[token_idx] if token_idx < len(morph) else [token]
                if not isinstance(segs, list) or len(segs) == 0:
                    segs = [token]

                if use_morphology:
                    root = str(segs[0])
                    affixes = [str(x) for x in segs[1:]]
                else:
                    root = str(token)
                    affixes = []

                root_id = graph.add_node(
                    node_type="ROOT",
                    text=root,
                    token_index=token_idx,
                    span=(token_idx, token_idx),
                    attributes={
                        "token": token,
                        "pos": str(pos_tags[token_idx]) if token_idx < len(pos_tags) else "UNK",
                        "ner": str(ner_tags[token_idx]) if token_idx < len(ner_tags) else "O",
                    },
                )
                root_node_ids.append(root_id)

                for affix in affixes:
                    affix_id = graph.add_node(
                        node_type="AFFIX",
                        text=affix,
                        token_index=token_idx,
                        span=(token_idx, token_idx),
                        attributes={"role": morpheme_role_map.get(affix, f"AFFIX_{affix}")},
                    )
                    if use_graph_structure:
                        graph.add_edge(root_id, affix_id, "HAS_AFFIX")
                        graph.add_edge(affix_id, root_id, "HAS_AFFIX")

            if use_graph_structure:
                for i in range(len(root_node_ids) - 1):
                    src = root_node_ids[i]
                    dst = root_node_ids[i + 1]
                    graph.add_edge(src, dst, "NEXT_TOKEN")
                    graph.add_edge(dst, src, "NEXT_TOKEN")

            if use_entity_nodes:
                for ent_idx, ent in enumerate(entities):
                    if not isinstance(ent, dict):
                        continue

                    text = ent.get("text")
                    start = ent.get("start")
                    end = ent.get("end")
                    ent_type = str(ent.get("type", "UNK")).strip() or "UNK"

                    if text is None or not isinstance(start, int) or not isinstance(end, int):
                        continue
                    if start < 0 or end >= len(tokens) or start > end:
                        continue

                    entity_id = graph.add_node(
                        node_type="ENTITY",
                        text=str(text),
                        span=(start, end),
                        attributes={
                            "entity_type": ent_type,
                            "entity_index": ent_idx,
                        },
                    )

                    if use_graph_structure:
                        for token_idx in range(start, end + 1):
                            root_id = root_node_ids[token_idx]
                            graph.add_edge(entity_id, root_id, "SPAN_OF")
                            graph.add_edge(root_id, entity_id, "SPAN_OF")

            if use_graph_structure:
                for node in graph.nodes:
                    graph.add_edge(node.node_id, node.node_id, "SELF_LOOP")

            return graph

    return AblationGraphConstructor()


def split_by_sentence(
    graphs,
    samples,
    train_ratio: float = 0.8,
    seed: int = 42,
):
    rng = random.Random(seed)
    idxs = list(range(len(samples)))
    rng.shuffle(idxs)

    split = int(len(idxs) * train_ratio)
    train_ids = set(idxs[:split])

    train_graphs, test_graphs = [], []
    train_samples, test_samples = [], []

    for i, (g, s) in enumerate(zip(graphs, samples)):
        if i in train_ids:
            train_graphs.append(g)
            train_samples.append(s)
        else:
            test_graphs.append(g)
            test_samples.append(s)

    return train_graphs, test_graphs, train_samples, test_samples


def build_pair_instances(
    graphs,
    samples,
    constructor,
    text_vocab,
    feature_vocabs,
    encoder,
    device: str = "cpu",
) -> List[PairInstance]:
    instances: List[PairInstance] = []

    with torch.no_grad():
        for graph, sample in zip(graphs, samples):
            graph_batch = graph_to_tensors(graph, constructor)
            encoded = encode_graph_for_rgcn(
                graph_batch=graph_batch,
                text_vocab=text_vocab,
                feature_vocabs=feature_vocabs,
                device=device,
            )
            z = encoder(**encoded)
            pairs, _ = build_candidate_pairs_with_features(graph, sample, z)

            for pair in pairs:
                if pair.gold_relation == "NONE":
                    continue

                instances.append(
                    PairInstance(
                        pair_embedding=pair.pair_embedding.detach().cpu(),
                        label=pair.gold_relation,
                        sentence_id=sample["sentence_id"],
                        head_text=pair.head_text,
                        tail_text=pair.tail_text,
                    )
                )

    return instances


def collate_pair_batch(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def train_classifier(
    train_instances: List[PairInstance],
    test_instances: List[PairInstance],
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    hidden_dim: int = 256,
    device: str = "cpu",
):
    if len(train_instances) == 0:
        raise ValueError("train_instances is empty. No training pairs were generated for this ablation setting.")
    if len(test_instances) == 0:
        raise ValueError("test_instances is empty. No test pairs were generated for this ablation setting.")

    label_encoder = SimpleLabelEncoder()
    label_encoder.fit([x.label for x in train_instances + test_instances])

    train_ds = PairDataset(train_instances, label_encoder)
    test_ds = PairDataset(test_instances, label_encoder)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_pair_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_pair_batch,
    )

    input_dim = train_instances[0].pair_embedding.numel()
    model = NeuralPairClassifier(
        input_dim=input_dim,
        num_labels=len(label_encoder),
        hidden_dim=hidden_dim,
    ).to(device)

    class_counts = np.bincount(
        label_encoder.transform([x.label for x in train_instances]),
        minlength=len(label_encoder),
    )
    class_weights = class_counts.sum() / np.maximum(class_counts, 1)
    class_weights = class_weights / class_weights.mean()
    class_weights = torch.tensor(class_weights, dtype=torch.float, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1:02d} | loss={total_loss / max(1, len(train_loader)):.4f}")

    model.eval()
    y_true_ids, y_pred_ids = [], []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(dim=-1).cpu().tolist()
            y_pred_ids.extend(preds)
            y_true_ids.extend(y.tolist())

    y_true = label_encoder.inverse_transform(y_true_ids)
    y_pred = label_encoder.inverse_transform(y_pred_ids)

    return model, label_encoder, y_true, y_pred


def make_json_safe_per_label(per_label):
    safe = {}
    for label, stats in per_label.items():
        if hasattr(stats, "__dict__"):
            safe[label] = stats.__dict__
        elif isinstance(stats, dict):
            safe[label] = stats
        else:
            safe[label] = str(stats)
    return safe


def run_ablation(
    ablation_name: str,
    data_path: str = "MERED_reduced_relations_v2.json",
    use_morphology: bool = True,
    use_graph_structure: bool = True,
    use_entity_nodes: bool = True,
    train_ratio: float = 0.8,
    seed: int = 42,
    device: str = "cpu",
):
    print(f"\n{'=' * 80}")
    print(f"ABLATION: {ablation_name}")
    print(
        f"use_morphology={use_morphology}, "
        f"use_graph_structure={use_graph_structure}, "
        f"use_entity_nodes={use_entity_nodes}"
    )
    print(f"{'=' * 80}")

    samples = load_mered(data_path)
    constructor = make_constructor(
        use_morphology=use_morphology,
        use_graph_structure=use_graph_structure,
        use_entity_nodes=use_entity_nodes,
    )
    graphs = constructor.build_many(samples)

    train_graphs, test_graphs, train_samples, test_samples = split_by_sentence(
        graphs,
        samples,
        train_ratio=train_ratio,
        seed=seed,
    )

    text_vocab = build_text_vocab_from_graphs(train_graphs)
    feature_vocabs = GraphFeatureVocabBuilder(train_graphs)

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

    train_instances = build_pair_instances(
        train_graphs,
        train_samples,
        constructor,
        text_vocab,
        feature_vocabs,
        encoder,
        device=device,
    )
    test_instances = build_pair_instances(
        test_graphs,
        test_samples,
        constructor,
        text_vocab,
        feature_vocabs,
        encoder,
        device=device,
    )

    print(f"Train pair instances: {len(train_instances)}")
    print(f"Test pair instances:  {len(test_instances)}")

    if len(train_instances) == 0 or len(test_instances) == 0:
        print(f"[Skipping] {ablation_name}: no pair instances generated for this setting.")
        return

    _, _, y_true, y_pred = train_classifier(
        train_instances=train_instances,
        test_instances=test_instances,
        epochs=30,
        batch_size=32,
        lr=1e-3,
        hidden_dim=256,
        device=device,
    )

    relation_result = evaluate_relations(
        gold=y_true,
        pred=y_pred,
        none_label="NONE",
        exclude_none_for_f1=False,
    )
    print_relation_report(relation_result)

    labels, cm = confusion_matrix_from_labels(y_true, y_pred)
    print_confusion_matrix(labels, cm)

    results = {
        "ablation": ablation_name,
        "accuracy": relation_result.accuracy,
        "micro_precision": relation_result.micro_precision,
        "micro_recall": relation_result.micro_recall,
        "micro_f1": relation_result.micro_f1,
        "macro_precision": relation_result.macro_precision,
        "macro_recall": relation_result.macro_recall,
        "macro_f1": relation_result.macro_f1,
        "per_label": make_json_safe_per_label(relation_result.per_label),
    }

    out_path = Path(f"ablation_{ablation_name.lower().replace(' ', '_')}.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_ablation(
        ablation_name="Full Neural",
        use_morphology=True,
        use_graph_structure=True,
        use_entity_nodes=True,
        device=device,
    )

    run_ablation(
        ablation_name="No Morphology",
        use_morphology=False,
        use_graph_structure=True,
        use_entity_nodes=True,
        device=device,
    )

    run_ablation(
        ablation_name="No Graph Structure",
        use_morphology=True,
        use_graph_structure=False,
        use_entity_nodes=True,
        device=device,
    )

    run_ablation(
        ablation_name="No Entity Nodes",
        use_morphology=True,
        use_graph_structure=True,
        use_entity_nodes=False,
        device=device,
    )