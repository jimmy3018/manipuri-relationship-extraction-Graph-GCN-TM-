from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


def normalize_label(x: Optional[str]) -> str:
    if x is None:
        return "UNK"
    x = str(x).strip()
    return x if x else "UNK"


def log(msg: str) -> None:
    print(f"[GRAPH] {msg}")


@dataclass
class Node:
    node_id: int
    node_type: str
    text: str
    token_index: Optional[int] = None
    span: Optional[Tuple[int, int]] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    src: int
    dst: int
    edge_type: str
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HeteroGraph:
    sentence_id: str
    sentence_text: str
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)

    def add_node(
        self,
        node_type: str,
        text: str,
        token_index: Optional[int] = None,
        span: Optional[Tuple[int, int]] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> int:
        node_id = len(self.nodes)
        self.nodes.append(
            Node(
                node_id=node_id,
                node_type=node_type,
                text=text,
                token_index=token_index,
                span=span,
                attributes=attributes or {},
            )
        )
        return node_id

    def add_edge(
        self,
        src: int,
        dst: int,
        edge_type: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.edges.append(Edge(src=src, dst=dst, edge_type=edge_type, attributes=attributes or {}))


def load_mered(path: str | Path) -> List[dict]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "instances" in data:
        data = data["instances"]

    if not isinstance(data, list):
        raise ValueError("MERED JSON must be a list or an object with 'instances'.")

    cleaned: List[dict] = []
    for i, sample in enumerate(data):
        if not isinstance(sample, dict):
            continue

        tokens = sample.get("tokens", [])
        morph = sample.get("morphological_segmentation", [])
        pos_tags = sample.get("pos_tags", [])
        ner_tags = sample.get("ner_tags", [])

        if not isinstance(tokens, list) or len(tokens) == 0:
            continue

        if not isinstance(morph, list):
            morph = []
        if not isinstance(pos_tags, list):
            pos_tags = []
        if not isinstance(ner_tags, list):
            ner_tags = []

        if len(morph) < len(tokens):
            morph = morph + [[tokens[j]] for j in range(len(morph), len(tokens))]
        else:
            morph = morph[:len(tokens)]

        if len(pos_tags) < len(tokens):
            pos_tags = pos_tags + ["UNK"] * (len(tokens) - len(pos_tags))
        else:
            pos_tags = pos_tags[:len(tokens)]

        if len(ner_tags) < len(tokens):
            ner_tags = ner_tags + ["O"] * (len(tokens) - len(ner_tags))
        else:
            ner_tags = ner_tags[:len(tokens)]

        cleaned.append(
            {
                "sentence_id": sample.get("sentence_id", f"MERED_AUTO_{i:04d}"),
                "sentence_text": sample.get("sentence_text", " ".join(map(str, tokens))),
                "tokens": [str(t) for t in tokens],
                "morphological_segmentation": morph,
                "pos_tags": [normalize_label(x) for x in pos_tags],
                "ner_tags": [normalize_label(x) for x in ner_tags],
                "entities": sample.get("entities", []),
                "relations": sample.get("relations", []),
                "morpheme_roles": sample.get("morpheme_roles", []),
                "metadata": sample.get("metadata", {}),
            }
        )

    log(f"Loaded {len(cleaned)} cleaned samples")
    return cleaned


def build_morpheme_role_map(sample: dict) -> Dict[str, str]:
    role_map: Dict[str, str] = {}
    for item in sample.get("morpheme_roles", []):
        if not isinstance(item, dict):
            continue
        morpheme = normalize_label(item.get("morpheme"))
        role = normalize_label(item.get("role"))
        role_map[morpheme] = role
    return role_map


class MeredGraphConstructor:
    EDGE_TYPES = ["HAS_AFFIX", "NEXT_TOKEN", "SPAN_OF", "SELF_LOOP"]
    NODE_TYPES = ["ROOT", "AFFIX", "ENTITY"]

    def __init__(self) -> None:
        self.edge_type_to_id = {t: i for i, t in enumerate(self.EDGE_TYPES)}
        self.node_type_to_id = {t: i for i, t in enumerate(self.NODE_TYPES)}

    def build_graph(self, sample: dict) -> HeteroGraph:
        graph = HeteroGraph(sentence_id=sample["sentence_id"], sentence_text=sample.get("sentence_text", ""))
        tokens = sample["tokens"]
        morph = sample["morphological_segmentation"]
        pos_tags = sample["pos_tags"]
        ner_tags = sample["ner_tags"]
        entities = sample.get("entities", [])
        morpheme_role_map = build_morpheme_role_map(sample)

        root_node_ids: List[int] = []

        for token_idx, token in enumerate(tokens):
            segs = morph[token_idx] if token_idx < len(morph) else [token]
            if not isinstance(segs, list) or len(segs) == 0:
                segs = [token]

            root = str(segs[0])
            affixes = [str(x) for x in segs[1:]]

            root_id = graph.add_node(
                node_type="ROOT",
                text=root,
                token_index=token_idx,
                span=(token_idx, token_idx),
                attributes={"token": token, "pos": normalize_label(pos_tags[token_idx]), "ner": normalize_label(ner_tags[token_idx])},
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
                graph.add_edge(root_id, affix_id, "HAS_AFFIX")
                graph.add_edge(affix_id, root_id, "HAS_AFFIX")

        for i in range(len(root_node_ids) - 1):
            graph.add_edge(root_node_ids[i], root_node_ids[i + 1], "NEXT_TOKEN")
            graph.add_edge(root_node_ids[i + 1], root_node_ids[i], "NEXT_TOKEN")

        for ent_idx, ent in enumerate(entities):
            if not isinstance(ent, dict):
                continue
            text, start, end = ent.get("text"), ent.get("start"), ent.get("end")
            ent_type = normalize_label(ent.get("type"))
            if text is None or not isinstance(start, int) or not isinstance(end, int):
                continue
            if start < 0 or end >= len(tokens) or start > end:
                continue

            entity_id = graph.add_node(
                node_type="ENTITY",
                text=str(text),
                span=(start, end),
                attributes={"entity_type": ent_type, "entity_index": ent_idx},
            )
            for token_idx in range(start, end + 1):
                root_id = root_node_ids[token_idx]
                graph.add_edge(entity_id, root_id, "SPAN_OF")
                graph.add_edge(root_id, entity_id, "SPAN_OF")

        for node in graph.nodes:
            graph.add_edge(node.node_id, node.node_id, "SELF_LOOP")

        return graph

    def build_many(self, samples: List[dict]) -> List[HeteroGraph]:
        return [self.build_graph(sample) for sample in samples]


@dataclass
class GraphTensors:
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    node_type_ids: torch.Tensor
    node_texts: List[str]
    node_attrs: List[Dict[str, Any]]


def graph_to_tensors(graph: HeteroGraph, constructor: MeredGraphConstructor) -> GraphTensors:
    edge_index = torch.tensor([[e.src for e in graph.edges], [e.dst for e in graph.edges]], dtype=torch.long)
    edge_type = torch.tensor([constructor.edge_type_to_id[e.edge_type] for e in graph.edges], dtype=torch.long)
    node_type_ids = torch.tensor([constructor.node_type_to_id[n.node_type] for n in graph.nodes], dtype=torch.long)
    return GraphTensors(
        edge_index=edge_index,
        edge_type=edge_type,
        node_type_ids=node_type_ids,
        node_texts=[n.text for n in graph.nodes],
        node_attrs=[n.attributes for n in graph.nodes],
    )
