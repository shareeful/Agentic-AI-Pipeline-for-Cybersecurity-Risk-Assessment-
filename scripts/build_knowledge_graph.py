import os
import sys
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.knowledge_graph import SecurityKnowledgeGraph


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    kg_dir = os.path.join(base_dir, "data", "kg")

    print(f"Building knowledge graph from: {kg_dir}")

    kg = SecurityKnowledgeGraph.build_graph_from_data(kg_dir)

    node_types = {}
    for node, data in kg.graph.nodes(data=True):
        ntype = data.get("node_type", "UNKNOWN")
        node_types[ntype] = node_types.get(ntype, 0) + 1

    edge_types = {}
    for src, tgt, data in kg.graph.edges(data=True):
        rel = data.get("relation", "UNKNOWN")
        edge_types[rel] = edge_types.get(rel, 0) + 1

    total_nodes = kg.graph.number_of_nodes()
    total_edges = kg.graph.number_of_edges()
    avg_degree = sum(d for _, d in kg.graph.degree()) / total_nodes if total_nodes > 0 else 0

    print(f"\nKnowledge Graph Statistics:")
    print(f"  Total nodes: {total_nodes}")
    print(f"  Total edges: {total_edges}")
    print(f"  Average degree: {avg_degree:.2f}")
    print(f"\nNode counts by type:")
    for ntype, count in sorted(node_types.items()):
        print(f"  {ntype}: {count}")

    print(f"\nEdge counts by relation:")
    for rel, count in sorted(edge_types.items()):
        print(f"  {rel}: {count}")

    cwe_nodes = [n for n, d in kg.graph.nodes(data=True) if d.get("node_type") == "CWE"]
    nist_nodes = [n for n, d in kg.graph.nodes(data=True) if d.get("node_type") == "NIST"]

    print(f"\nValidating 10 random CWE→NIST paths:")
    random.seed(42)
    validated = 0
    for _ in range(20):
        if validated >= 10:
            break
        cwe = random.choice(cwe_nodes)
        controls = kg.traverse_to_controls([cwe], [])
        if controls:
            nist = controls[0]
            print(f"  {cwe} → ... → {nist} [OK] ({len(controls)} controls reachable)")
            validated += 1

    if validated < 10:
        print(f"  (Only {validated} CWE→NIST paths found in graph)")

    print(f"\nKnowledge graph build complete.")


if __name__ == "__main__":
    main()
