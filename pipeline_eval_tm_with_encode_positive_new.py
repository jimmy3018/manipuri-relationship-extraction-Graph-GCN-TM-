#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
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
    encoder.load_state_dict(
        torch.load(Path(rgcn_artifact_dir) / "rgcn_encoder_positive.pt", map_location="cpu")
    )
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
    all_features = []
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
                all_features.append(feat)

    if X_rows:
        X = torch.stack(X_rows, dim=0).numpy().astype("uint32")
    else:
        X = torch.empty(0, len(feature_vocab), dtype=torch.int32).numpy().astype("uint32")

    return all_pairs, all_features, X, y_gold, tm, label_encoder, feature_vocab


def tm_ta_action(tm, class_id: int, clause_id: int, ta_id: int) -> int:
    if hasattr(tm, "ta_action"):
        return int(tm.ta_action(class_id, clause_id, ta_id))
    if hasattr(tm, "get_ta_action"):
        return int(tm.get_ta_action(class_id, clause_id, ta_id))
    raise AttributeError("TM object has no ta_action/get_ta_action method.")


def clause_to_text(tm, class_id: int, clause_id: int, feature_names: List[str]) -> str:
    n_features = len(feature_names)
    literals = []

    for ta_id in range(2 * n_features):
        action = tm_ta_action(tm, class_id, clause_id, ta_id)
        if action != 1:
            continue

        if ta_id < n_features:
            literals.append(feature_names[ta_id])
        else:
            literals.append(f"NOT_{feature_names[ta_id - n_features]}")

    if not literals:
        return "(empty clause)"
    return " AND ".join(literals)


def save_predictions(all_pairs, all_features, y_pred, out_path: str = "predictions.json"):
    output = []
    for idx, (pair, feat, pred_label) in enumerate(zip(all_pairs, all_features, y_pred)):
        output.append(
            {
                "id": idx,
                "head": pair.head_text,
                "tail": pair.tail_text,
                "head_type": pair.head_type,
                "tail_type": pair.tail_type,
                "gold": pair.gold_relation,
                "pred": pred_label,
                "features": feat,
            }
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[Saved] {out_path}")


def save_feature_names(feature_vocab, out_path: str = "feature_names.txt"):
    if hasattr(feature_vocab, "itos"):
        feature_names = feature_vocab.itos
    elif hasattr(feature_vocab, "feature_names"):
        feature_names = feature_vocab.feature_names
    else:
        raise AttributeError("feature_vocab has neither 'itos' nor 'feature_names'.")

    with open(out_path, "w", encoding="utf-8") as f:
        for i, name in enumerate(feature_names):
            f.write(f"{i}\t{name}\n")

    print(f"[Saved] {out_path}")
    return feature_names


def save_tm_rules(
    tm,
    label_encoder,
    feature_names,
    out_path: str = "tm_rules.txt",
    num_clauses: int = 2000,
):
    class_names = getattr(label_encoder, "itos", None)
    if class_names is None:
        class_names = getattr(label_encoder, "classes_", None)
    if class_names is None:
        raise AttributeError("label_encoder has neither 'itos' nor 'classes_'.")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("TM LOGICAL PATTERN REPORT\n")
        f.write("=" * 50 + "\n\n")

        for class_id, class_name in enumerate(class_names):
            f.write(f"\n===== RELATION: {class_name} =====\n\n")

            for clause_id in range(num_clauses):
                clause_text = clause_to_text(tm, class_id, clause_id, feature_names)
                if clause_text == "(empty clause)":
                    continue

                polarity = "positive" if clause_id % 2 == 0 else "negative"
                f.write(f"Clause {clause_id} | {polarity}\n")
                f.write(f"Rule: {clause_text}\n\n")

    print(f"[Saved] {out_path}")


def run_tm_encoder_pipeline_eval(
    data_path: str = "MERED_reduced_relations_v2.json",
    rgcn_artifact_dir: str = "rgcn_artifacts_positive",
    tm_artifact_dir: str = "tm_artifacts_encoder_positive",
):
    all_pairs, all_features, X, y_gold, tm, label_encoder, feature_vocab = build_eval_dataset(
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

    print("\n[Prediction Preview]")
    for i, (pair, pred_label) in enumerate(zip(all_pairs[:20], y_pred[:20])):
        print(
            f"{i+1}. HEAD={pair.head_text} [{pair.head_type}] | "
            f"TAIL={pair.tail_text} [{pair.tail_type}] | "
            f"GOLD={pair.gold_relation} | PRED={pred_label}"
        )

    feature_names = save_feature_names(feature_vocab, "feature_names.txt")
    save_predictions(all_pairs, all_features, y_pred, "predictions.json")
    save_tm_rules(tm, label_encoder, feature_names, "tm_rules.txt", num_clauses=2000)


if __name__ == "__main__":
    run_tm_encoder_pipeline_eval()