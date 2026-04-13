#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List

import torch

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


def load_tm_encoder_artifacts(
    rgcn_artifact_dir: str = "rgcn_artifacts_positive",
    tm_artifact_dir: str = "tm_artifacts_encoder_positive",
):
    rgcn_artifact_dir = Path(rgcn_artifact_dir)
    tm_artifact_dir = Path(tm_artifact_dir)

    with open(tm_artifact_dir / "tm_model.pkl", "rb") as f:
        tm = pickle.load(f)
    with open(tm_artifact_dir / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    with open(tm_artifact_dir / "feature_vocab.pkl", "rb") as f:
        feature_vocab = pickle.load(f)
    with open(tm_artifact_dir / "embedding_binarizer.pkl", "rb") as f:
        emb_binarizer = pickle.load(f)

    return tm, label_encoder, feature_vocab, emb_binarizer


def build_encoder(data_path: str, rgcn_artifact_dir: str = "rgcn_artifacts_positive"):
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
    )
    encoder.load_state_dict(torch.load(Path(rgcn_artifact_dir) / "rgcn_encoder_positive.pt", map_location="cpu"))
    encoder.eval()

    return samples, graphs, graph_batches, text_vocab, feature_vocabs, encoder


def build_eval_dataset(
    data_path: str = "MERED_reduced_relations_v2.json",
    rgcn_artifact_dir: str = "rgcn_artifacts_positive",
    tm_artifact_dir: str = "tm_artifacts_encoder_positive",
):
    tm, label_encoder, feature_vocab, emb_binarizer = load_tm_encoder_artifacts(
        rgcn_artifact_dir=rgcn_artifact_dir,
        tm_artifact_dir=tm_artifact_dir,
    )

    samples, graphs, graph_batches, text_vocab, feature_vocabs, encoder = build_encoder(
        data_path=data_path,
        rgcn_artifact_dir=rgcn_artifact_dir,
    )

    all_pairs = []
    X_rows = []
    y_gold = []

    with torch.no_grad():
        for graph, sample, graph_batch in zip(graphs, samples, graph_batches):
            encoded = encode_graph_for_rgcn(
                graph_batch=graph_batch,
                text_vocab=text_vocab,
                feature_vocabs=feature_vocabs,
                device="cpu",
            )
            z = encoder(**encoded)
            pairs, _ = build_candidate_pairs_with_features(graph, sample, z)

            for pair in pairs:
                if pair.gold_relation == "NONE":
                    continue
                feat = dict(pair.feature_dict)
                feat.update(emb_binarizer.transform_one(pair.pair_embedding))
                X_rows.append(feature_vocab.transform(feat))
                y_gold.append(pair.gold_relation)
                all_pairs.append(pair)

    if X_rows:
        X = torch.stack(X_rows, dim=0).numpy().astype("uint32")
    else:
        X = torch.empty(0, len(feature_vocab), dtype=torch.int32).numpy().astype("uint32")

    return all_pairs, X, y_gold, tm, label_encoder


def run_tm_encoder_pipeline_eval(
    data_path: str = "MERED_reduced_relations_v2.json",
    rgcn_artifact_dir: str = "rgcn_artifacts_positive",
    tm_artifact_dir: str = "tm_artifacts_encoder_positive",
):
    all_pairs, X, y_gold, tm, label_encoder = build_eval_dataset(
        data_path=data_path,
        rgcn_artifact_dir=rgcn_artifact_dir,
        tm_artifact_dir=tm_artifact_dir,
    )

    print(f"[TM+ENC+ EVAL] Positive candidate pairs: {len(all_pairs)}")
    print(f"[TM+ENC+ EVAL] Feature matrix shape: {tuple(X.shape)}")

    y_pred_ids = tm.predict(X)
    y_pred = label_encoder.inverse_transform(y_pred_ids)

    relation_result = evaluate_relations(
        gold=y_gold,
        pred=y_pred,
        none_label="NONE",
        exclude_none_for_f1=False,
    )
    print_relation_report(relation_result)

    labels, cm = confusion_matrix_from_labels(y_gold, y_pred)
    print_confusion_matrix(labels, cm)

    print("\\n[Prediction Preview]")
    for i, (pair, pred_label) in enumerate(zip(all_pairs[:20], y_pred[:20])):
        print(
            f"{i+1}. HEAD={pair.head_text} [{pair.head_type}] | "
            f"TAIL={pair.tail_text} [{pair.tail_type}] | "
            f"GOLD={pair.gold_relation} | PRED={pred_label}"
        )


if __name__ == "__main__":
    run_tm_encoder_pipeline_eval()