import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.knowledge_graph import SecurityKnowledgeGraph
from src.metrics import compute_map_at_k, compute_precision_recall_at_k


def load_ground_truth(data_dir):
    gt_path = os.path.join(data_dir, "cisa_advisory_controls.json")
    with open(gt_path) as f:
        return json.load(f)


def random_baseline(kg, n=5):
    nist_nodes = [n for n, d in kg.graph.nodes(data=True) if d.get("node_type") == "NIST"]
    np.random.shuffle(nist_nodes)
    return nist_nodes[:n]


def cwe_nist_rulebased(cwe_ids, kg, n=5):
    controls = kg.traverse_to_controls(cwe_ids, [])
    return controls[:n] if controls else random_baseline(kg, n)


def rag_only(description, kg, n=5):
    results = kg.dense_retrieve(description, top_k=n * 2)
    nist = [r for r in results if kg.graph.nodes.get(r, {}).get("node_type") == "NIST"]
    return nist[:n]


def graph_rag_no_mab(cwe_ids, techniques, description, kg, n=5):
    graph_controls = kg.traverse_to_controls(cwe_ids, techniques)
    rag_controls = rag_only(description, kg, n * 2)
    combined = list(set(graph_controls + rag_controls))
    return combined[:n]


def proposed(cwe_ids, techniques, description, kg, deployed, n=5):
    candidates = graph_rag_no_mab(cwe_ids, techniques, description, kg, n * 3)
    candidates = [c for c in candidates if c not in deployed]
    residual = set(techniques)
    selected = kg.greedy_set_cover(candidates, residual, n)
    if len(selected) < n:
        for c in candidates:
            if c not in selected and len(selected) < n:
                selected.append(c)
    return selected[:n]


def run_experiment():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    kg_dir = os.path.join(data_dir, "kg")

    kg = SecurityKnowledgeGraph.build_graph_from_data(kg_dir)
    ground_truth = load_ground_truth(data_dir)

    test_cases = []
    for cve_id, gt_data in ground_truth.items():
        test_cases.append({
            "cve_id": cve_id,
            "cwe_ids": ["CWE-89", "CWE-79"],
            "techniques": ["T1190", "T1059"],
            "description": gt_data["summary"],
            "gt_controls": set(gt_data["controls"]),
            "deployed": set(),
        })

    k_values = [1, 3, 5]

    method_names = ["Random", "CWE→NIST Rule", "RAG-Only", "Graph+RAG", "Proposed"]

    results = {name: {k: {"p": [], "r": [], "map": []} for k in k_values} for name in method_names}

    np.random.seed(42)

    for case in test_cases:
        for k in k_values:
            rec_random = random_baseline(kg, k)
            rec_rulebased = cwe_nist_rulebased(case["cwe_ids"], kg, k)
            rec_rag = rag_only(case["description"], kg, k)
            rec_graph_rag = graph_rag_no_mab(case["cwe_ids"], case["techniques"], case["description"], kg, k)
            rec_proposed = proposed(case["cwe_ids"], case["techniques"], case["description"], kg, case["deployed"], k)

            gt_set = case["gt_controls"]

            for name, rec in zip(method_names, [rec_random, rec_rulebased, rec_rag, rec_graph_rag, rec_proposed]):
                p, r = compute_precision_recall_at_k([rec], [gt_set], k)
                map_k = compute_map_at_k([rec], [gt_set], k)
                results[name][k]["p"].append(p)
                results[name][k]["r"].append(r)
                results[name][k]["map"].append(map_k)

    print("\nRQ2: Control Recommendation Results")

    for k in k_values:
        print(f"\nk={k}")
        print(f"{'Method':<20} {'P@k':>8} {'R@k':>8} {'MAP@k':>8}")
        print("-" * 50)
        for name in method_names:
            p_mean = np.mean(results[name][k]["p"])
            r_mean = np.mean(results[name][k]["r"])
            map_mean = np.mean(results[name][k]["map"])
            print(f"{name:<20} {p_mean:.3f}    {r_mean:.3f}    {map_mean:.3f}")

    results_dir = os.path.join(base_dir, "results", "figures")
    os.makedirs(results_dir, exist_ok=True)

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(k_values))
    width = 0.15
    colors = sns.color_palette("husl", len(method_names))

    for i, name in enumerate(method_names):
        map_means = [np.mean(results[name][k]["map"]) for k in k_values]
        ax.bar(x + i * width, map_means, width, label=name, color=colors[i])

    ax.set_xlabel("k")
    ax.set_ylabel("MAP@k")
    ax.set_title("Mean Average Precision at k (RQ2)")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels([f"k={k}" for k in k_values])
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "map_at_k.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nMAP@k chart saved to results/figures/map_at_k.png")


if __name__ == "__main__":
    run_experiment()
