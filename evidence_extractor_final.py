#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path


PRED_FILE = "predictions.json"
RULES_FILE = "tm_rules.txt"

MORPH_KEYS = [
    "HAS_GENITIVE",
    "HAS_LOCATIVE",
    "HAS_CONJUNCTIVE",
    "HAS_COPULA",
    "BETWEEN_HAS_GENITIVE",
    "BETWEEN_HAS_LOCATIVE",
    "BETWEEN_HAS_CONJUNCTIVE",
    "BETWEEN_HAS_COPULA",
    "HEAD_HAS_GENITIVE",
    "HEAD_HAS_LOCATIVE",
    "TAIL_HAS_GENITIVE",
    "TAIL_HAS_LOCATIVE",
]

STRUCT_KEYS = [
    "SAME_SENTENCE",
    "GRAPH_CONNECTED",
    "HEAD_BEFORE_TAIL",
    "TAIL_BEFORE_HEAD",
    "DIST_EQ_0",
    "DIST_LE_2",
    "DIST_LE_5",
    "DIST_GT_5",
]

PAIR_PREFIXES = ["PAIR_", "HEAD_TYPE_", "TAIL_TYPE_"]


def load_predictions(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def has_any_prefix(feat_dict: dict, prefixes: list[str]) -> bool:
    return any(v == 1 and any(k.startswith(p) for p in prefixes) for k, v in feat_dict.items())


def active_feats_with_prefix(feat_dict: dict, prefixes: list[str]) -> list[str]:
    out = []
    for k, v in feat_dict.items():
        if v == 1 and any(k.startswith(p) for p in prefixes):
            out.append(k)
    return sorted(out)


def active_feats_from_list(feat_dict: dict, keys: list[str]) -> list[str]:
    return sorted([k for k in keys if feat_dict.get(k, 0) == 1])


def analyze_predictions(preds: list[dict]):
    rel_stats = defaultdict(lambda: {
        "total": 0,
        "correct": 0,
        "with_morph": 0,
        "correct_with_morph": 0,
        "with_struct": 0,
        "correct_with_struct": 0,
        "with_pair": 0,
        "correct_with_pair": 0,
    })

    strong_examples = defaultdict(list)
    confusion = Counter()

    for item in preds:
        gold = item["gold"]
        pred = item["pred"]
        feats = item["features"]

        morph_feats = active_feats_from_list(feats, MORPH_KEYS)
        struct_feats = active_feats_from_list(feats, STRUCT_KEYS)
        pair_feats = active_feats_with_prefix(feats, PAIR_PREFIXES)

        is_correct = gold == pred

        rel_stats[gold]["total"] += 1
        if is_correct:
            rel_stats[gold]["correct"] += 1

        if morph_feats:
            rel_stats[gold]["with_morph"] += 1
            if is_correct:
                rel_stats[gold]["correct_with_morph"] += 1

        if struct_feats:
            rel_stats[gold]["with_struct"] += 1
            if is_correct:
                rel_stats[gold]["correct_with_struct"] += 1

        if pair_feats:
            rel_stats[gold]["with_pair"] += 1
            if is_correct:
                rel_stats[gold]["correct_with_pair"] += 1

        if is_correct and (morph_feats or struct_feats or pair_feats):
            if len(strong_examples[gold]) < 3:
                strong_examples[gold].append({
                    "head": item["head"],
                    "tail": item["tail"],
                    "head_type": item["head_type"],
                    "tail_type": item["tail_type"],
                    "morph_feats": morph_feats,
                    "struct_feats": struct_feats,
                    "pair_feats": pair_feats[:6],
                })

        if not is_correct:
            confusion[(gold, pred)] += 1

    return rel_stats, strong_examples, confusion


def parse_tm_rules(path: str):
    relation_rules = defaultdict(list)
    current_relation = None

    rel_pat = re.compile(r"^===== RELATION:\s*(.+?)\s*=====")
    clause_pat = re.compile(r"^Clause\s+(\d+)\s+\|\s+(positive|negative)")
    rule_pat = re.compile(r"^Rule:\s*(.+)$")

    current_clause = None
    current_polarity = None

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            m = rel_pat.match(line)
            if m:
                current_relation = m.group(1)
                continue

            m = clause_pat.match(line)
            if m:
                current_clause = int(m.group(1))
                current_polarity = m.group(2)
                continue

            m = rule_pat.match(line)
            if m and current_relation is not None:
                relation_rules[current_relation].append({
                    "clause_id": current_clause,
                    "polarity": current_polarity,
                    "rule": m.group(1),
                })

    return relation_rules


def rule_feature_summary(relation_rules):
    summary = defaultdict(lambda: {
        "morph_rules": 0,
        "struct_rules": 0,
        "pair_rules": 0,
        "sample_rules": [],
    })

    for rel, rules in relation_rules.items():
        for r in rules:
            text = r["rule"]

            has_morph = any(k in text for k in MORPH_KEYS)
            has_struct = any(k in text for k in STRUCT_KEYS)
            has_pair = any(p in text for p in PAIR_PREFIXES)

            if has_morph:
                summary[rel]["morph_rules"] += 1
            if has_struct:
                summary[rel]["struct_rules"] += 1
            if has_pair:
                summary[rel]["pair_rules"] += 1

            if len(summary[rel]["sample_rules"]) < 3 and (has_morph or has_struct or has_pair):
                summary[rel]["sample_rules"].append(r)

    return summary


def save_report(rel_stats, strong_examples, confusion, rule_summary, out_path="model_evidence_report.txt"):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("MODEL EVIDENCE REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write("1. RELATION-WISE EVIDENCE SUMMARY\n")
        f.write("-" * 80 + "\n")
        for rel, s in sorted(rel_stats.items()):
            acc = s["correct"] / s["total"] if s["total"] else 0.0
            morph_acc = s["correct_with_morph"] / s["with_morph"] if s["with_morph"] else 0.0
            struct_acc = s["correct_with_struct"] / s["with_struct"] if s["with_struct"] else 0.0
            pair_acc = s["correct_with_pair"] / s["with_pair"] if s["with_pair"] else 0.0

            f.write(f"\nRelation: {rel}\n")
            f.write(f"  Total: {s['total']}\n")
            f.write(f"  Correct: {s['correct']}\n")
            f.write(f"  Accuracy: {acc:.4f}\n")
            f.write(f"  With Morphological Cues: {s['with_morph']} | Accuracy on these: {morph_acc:.4f}\n")
            f.write(f"  With Structural Cues:   {s['with_struct']} | Accuracy on these: {struct_acc:.4f}\n")
            f.write(f"  With Pair/Type Cues:    {s['with_pair']} | Accuracy on these: {pair_acc:.4f}\n")

        f.write("\n\n2. TOP MISCLASSIFICATION PATTERNS\n")
        f.write("-" * 80 + "\n")
        for (gold, pred), count in confusion.most_common(10):
            f.write(f"{gold} -> {pred}: {count}\n")

        f.write("\n\n3. REPRESENTATIVE CORRECT EXAMPLES WITH CUES\n")
        f.write("-" * 80 + "\n")
        for rel, examples in sorted(strong_examples.items()):
            if not examples:
                continue
            f.write(f"\nRelation: {rel}\n")
            for ex in examples:
                f.write(
                    f"  {ex['head']} [{ex['head_type']}] -> "
                    f"{ex['tail']} [{ex['tail_type']}]\n"
                )
                if ex["morph_feats"]:
                    f.write(f"    Morph cues: {', '.join(ex['morph_feats'])}\n")
                if ex["struct_feats"]:
                    f.write(f"    Structural cues: {', '.join(ex['struct_feats'])}\n")
                if ex["pair_feats"]:
                    f.write(f"    Pair/type cues: {', '.join(ex['pair_feats'])}\n")

        f.write("\n\n4. TM RULE EVIDENCE SUMMARY\n")
        f.write("-" * 80 + "\n")
        for rel, s in sorted(rule_summary.items()):
            f.write(f"\nRelation: {rel}\n")
            f.write(f"  Rules containing morphological cues: {s['morph_rules']}\n")
            f.write(f"  Rules containing structural cues:   {s['struct_rules']}\n")
            f.write(f"  Rules containing pair/type cues:   {s['pair_rules']}\n")
            for r in s["sample_rules"]:
                f.write(
                    f"    Clause {r['clause_id']} ({r['polarity']}): {r['rule']}\n"
                )

    print(f"[Saved] {out_path}")


def save_latex_table(rel_stats, out_path="morphology_evidence_table.tex"):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\small\n")
        f.write("\\begin{tabular}{lccc}\n")
        f.write("\\hline\n")
        f.write("\\textbf{Relation} & \\textbf{With Morph Cues} & \\textbf{With Struct Cues} & \\textbf{Accuracy} \\\\\n")
        f.write("\\hline\n")
        for rel, s in sorted(rel_stats.items()):
            acc = s["correct"] / s["total"] if s["total"] else 0.0
            f.write(
                f"{rel.replace('_', '\\_')} & "
                f"{s['with_morph']}/{s['total']} & "
                f"{s['with_struct']}/{s['total']} & "
                f"{acc:.2f} \\\\\n"
            )
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Distribution of structural and morphology-aware cues across relation classes.}\n")
        f.write("\\label{tab:morph_evidence}\n")
        f.write("\\end{table}\n")

    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    preds = load_predictions(PRED_FILE)
    rel_stats, strong_examples, confusion = analyze_predictions(preds)

    relation_rules = parse_tm_rules(RULES_FILE)
    rule_summary = rule_feature_summary(relation_rules)

    save_report(rel_stats, strong_examples, confusion, rule_summary, "model_evidence_report.txt")
    save_latex_table(rel_stats, "morphology_evidence_table.tex")