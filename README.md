# 🧠 Manipuri Relation Extraction using Morphology-Aware Graphs + Tsetlin Machine

A **neuro-symbolic framework** for entity relationship extraction (ERE) in low-resource, morphologically rich languages like Manipuri.

This work introduces a **parser-independent, morphology-aware graph representation** combined with a **Tsetlin Machine (TM)** for interpretable and high-precision relation classification.

---

## 🚀 Key Highlights

- 🔹 Parser-free graph-based relation extraction
- 🔹 Affixes modeled as graph nodes (novel contribution)
- 🔹 Neuro-symbolic learning with Tsetlin Machine
- 🔹 Works effectively in low-resource settings
- 🔹 Achieves **91.72% accuracy / 91.16% Macro-F1**

---

## 📊 Results

| Model | Accuracy | Macro-F1 |
|------|--------|---------|
| BiLSTM | 44.7% | 34.5% |
| CNN-BiLSTM | 47.3% | 36.1% |
| GCN | 53.5% | 47.6% |
| XLM-R | ~28–31% | ~5–17% |
| **R-GCN + TM (Proposed)** | **91.72%** | **91.16%** |

---

## 🧩 Framework Overview

### 🔹 Step 1: Morphology-Aware Graph Construction
- Tokens are decomposed into:
  - **Root nodes**
  - **Affix nodes (suffixes, case markers, TAM)**
- Affixes are treated as **first-class nodes**
- Graph edges encode:
  - token adjacency
  - morphological relations
  - entity spans

### 🔹 Step 2: R-GCN Encoder
- Learns contextual embeddings over heterogeneous graphs
- Captures:
  - entity interactions
  - morphological role propagation
  - structural dependencies

### 🔹 Step 3: Tsetlin Machine (TM)
- Converts features into **interpretable logical clauses**
- Handles:
  - sparse data
  - class imbalance
- Produces **rule-based decisions**

---

## 📂 Dataset: MERED

We introduce **MERED (Manipuri Entity Relationship Extraction Dataset)**:

- 📌 Manually annotated
- 📌 Designed for low-resource settings
- 📌 Covers relations such as:
  - AFFECTS, LOCATED_IN, HOLDS_TITLE, TREATS, etc.
- 📌 Includes:
  - tokens
  - POS, NER
  - morphological segmentation
  - entity spans and relations

---

## 🛠️ Installation

```bash
git clone https://github.com/jimmy3018/manipuri-relationship-extraction-Graph-GCN-TM-.git
cd manipuri-relationship-extraction-Graph-GCN-TM-

Train R-GCN: python rgcn_train_positive.py
Train TM: python tm_train_encode_positive.py
Evaluation:
1. pipeline_eval_tm_with_encode_positive_new.py
2. baselines implemented
	•	BiLSTM
	•	CNN + BiLSTM
	•	Dependency-based GCN
	•	XLM-R (multilingual transformer)
	•	R-GCN (neural-only baseline)

@article{manipuri_rgcn_tm,
  title={Neuro-Symbolic Relation Extraction for Morphologically Rich Languages},
  author={Jimmy Laishram},
  year={2026}
}
