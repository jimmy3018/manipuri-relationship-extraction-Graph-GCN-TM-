#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from collections import defaultdict

# ===== INPUT FILES =====
DATA_FILE = "mered.json"        # your dataset
PRED_FILE = "predictions.json"       # predictions (with gold + pred)
TM_RULES_FILE = "tm_rules.txt"       # your TM output log

# ===== CONFIG =====
MORPH_FEATURES = [
    "HAS_GENITIVE",
    "HAS_LOCATIVE",
    "HAS_ABLATIVE",
    "HAS_COPULA",
    "BETWEEN_HAS_GENITIVE",
    "BETWEEN_HAS_LOCATIVE"
]

# =========================================
# 1. LOAD DATA
# =========================================

with open(DATA_FILE) as f:
    data = json.load(f)

with open(PRED_FILE) as f:
    preds = json.load(f)

# Expected format per item:
# {
#   "id": "...",
#   "relation": "...",
#   "features": {...},
#   "gold": "...",
#   "pred": "..."
# }

# =========================================
# 2. MORPHOLOGY VS PERFORMANCE
# =========================================

relation_stats = defaultdict(lambda: {
    "total": 0,
    "correct": 0,
    "with_morph": 0,
    "correct_with_morph": 0
})

for item in preds:
    rel = item["gold"]
    pred = item["pred"]
    feats = item["features"]

    has_morph = any(feats.get(f, 0) == 1 for f in MORPH_FEATURES)

    relation_stats[rel]["total"] += 1
    if pred == rel:
        relation_stats[rel]["correct"] += 1

    if has_morph:
        relation_stats[rel]["with_morph"] += 1
        if pred == rel:
            relation_stats[rel]["correct_with_morph"] += 1

# =========================================
# 3. PRINT ANALYSIS
# =========================================

print("\n===== MORPHOLOGY IMPACT ANALYSIS =====\n")

for rel, stats in relation_stats.items():
    total = stats["total"]
    correct = stats["correct"]
    morph_total = stats["with_morph"]
    morph_correct = stats["correct_with_morph"]

    acc = correct / total if total else 0
    morph_acc = morph_correct / morph_total if morph_total else 0

    print(f"Relation: {rel}")
    print(f"  Accuracy: {acc:.3f}")
    print(f"  Morph Present: {morph_total}/{total}")
    print(f"  Accuracy (with morph): {morph_acc:.3f}")
    print()

# =========================================
# 4. EXTRACT TM CLAUSE EVIDENCE
# =========================================

print("\n===== TM MORPHOLOGY CLAUSE EVIDENCE =====\n")

morph_clause_count = defaultdict(int)

with open(TM_RULES_FILE) as f:
    for line in f:
        for feat in MORPH_FEATURES:
            if feat in line:
                morph_clause_count[feat] += 1

for feat, count in morph_clause_count.items():
    print(f"{feat}: {count} clauses")

# =========================================
# 5. EXTRACT STRONG EXAMPLES
# =========================================

print("\n===== STRONG MORPHOLOGY EXAMPLES =====\n")

for item in preds[:50]:  # sample first 50
    feats = item["features"]
    has_morph = any(feats.get(f, 0) == 1 for f in MORPH_FEATURES)

    if has_morph and item["gold"] == item["pred"]:
        print(f"Sentence ID: {item['id']}")
        print(f"Relation: {item['gold']}")
        print(f"Features: {[f for f in MORPH_FEATURES if feats.get(f, 1)==1]}")
        print()