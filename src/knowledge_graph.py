import json
import os
import math
import numpy as np
import networkx as nx
from typing import Optional


class SecurityKnowledgeGraph:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.node_metadata = {}
        self._embedder = None
        self._node_embeddings = None
        self._node_ids_list = None

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("BAAI/bge-large-en-v1.5")
        return self._embedder

    def _build_node_embeddings(self):
        if self._node_embeddings is None:
            embedder = self._get_embedder()
            self._node_ids_list = list(self.graph.nodes())
            texts = []
            for nid in self._node_ids_list:
                meta = self.node_metadata.get(nid, {})
                texts.append(f"{nid} {meta.get('name', '')} {meta.get('description', '')}")
            self._node_embeddings = embedder.encode(texts, normalize_embeddings=True)

    @classmethod
    def build_graph_from_data(cls, data_dir: str) -> "SecurityKnowledgeGraph":
        kg = cls()

        for fname, node_type in [
            ("cwe_nodes.json", "CWE"),
            ("attack_nodes.json", "ATTACK"),
            ("d3fend_nodes.json", "D3FEND"),
            ("nist_nodes.json", "NIST"),
        ]:
            fpath = os.path.join(data_dir, fname)
            with open(fpath) as f:
                nodes = json.load(f)
            for node in nodes:
                nid = node["id"]
                kg.graph.add_node(nid, node_type=node_type)
                kg.node_metadata[nid] = node

        edges_path = os.path.join(data_dir, "edges.json")
        with open(edges_path) as f:
            edges = json.load(f)
        for edge in edges:
            kg.graph.add_edge(edge["source"], edge["target"], relation=edge["relation"])

        return kg

    def traverse_to_controls(self, cwe_ids: list, attack_techniques: list) -> list:
        controls = set()

        for cwe_id in cwe_ids:
            if cwe_id not in self.graph:
                continue
            for attack_node in self.graph.successors(cwe_id):
                if self.graph.nodes[attack_node].get("node_type") != "ATTACK":
                    continue
                for d3fend_node in self.graph.successors(attack_node):
                    if self.graph.nodes[d3fend_node].get("node_type") != "D3FEND":
                        continue
                    for nist_node in self.graph.successors(d3fend_node):
                        if self.graph.nodes[nist_node].get("node_type") == "NIST":
                            controls.add(nist_node)

        for tech in attack_techniques:
            if tech not in self.graph:
                continue
            for d3fend_node in self.graph.successors(tech):
                if self.graph.nodes[d3fend_node].get("node_type") != "D3FEND":
                    continue
                for nist_node in self.graph.successors(d3fend_node):
                    if self.graph.nodes[nist_node].get("node_type") == "NIST":
                        controls.add(nist_node)

        return list(controls)

    def get_mitigated_techniques(self, control_id: str) -> set:
        techniques = set()
        if control_id not in self.graph:
            return techniques

        for d3fend_node in self.graph.predecessors(control_id):
            if self.graph.nodes[d3fend_node].get("node_type") != "D3FEND":
                continue
            for attack_node in self.graph.predecessors(d3fend_node):
                if self.graph.nodes[attack_node].get("node_type") == "ATTACK":
                    techniques.add(attack_node)

        return techniques

    def get_control_description(self, control_id: str) -> str:
        meta = self.node_metadata.get(control_id, {})
        return meta.get("description", "")

    def greedy_set_cover(self, candidates: list, residual_techniques: set, k: int) -> list:
        selected = []
        covered = set()
        remaining = set(residual_techniques)

        for _ in range(k):
            if not remaining:
                break

            best_candidate = None
            best_gain = -1

            for c in candidates:
                if c in selected:
                    continue
                mitigated = self.get_mitigated_techniques(c)
                gain = len(mitigated & remaining - covered)
                if gain > best_gain:
                    best_gain = gain
                    best_candidate = c

            if best_candidate is None or best_gain == 0:
                break

            selected.append(best_candidate)
            mitigated = self.get_mitigated_techniques(best_candidate)
            covered |= mitigated
            remaining -= mitigated

        return selected

    def dense_retrieve(self, query_text: str, top_k: int = 10) -> list:
        self._build_node_embeddings()
        embedder = self._get_embedder()
        query_emb = embedder.encode([query_text], normalize_embeddings=True)[0]

        scores = self._node_embeddings @ query_emb
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [self._node_ids_list[i] for i in top_indices]
