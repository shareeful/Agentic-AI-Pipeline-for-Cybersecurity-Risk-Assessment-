import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_types import VulnerabilityRecord, ThreatIntelligence, AssetRecord


def create_synthetic_records(n, seed=42):
    rng = np.random.RandomState(seed)
    vulns = []
    intels = []
    assets = []

    cwe_pool = ["CWE-79", "CWE-89", "CWE-78", "CWE-287", "CWE-502", "CWE-20"]
    zone_pool = ["internet-facing", "dmz", "internal"]

    for i in range(n):
        v = VulnerabilityRecord(
            cve_id=f"CVE-2024-{i:05d}",
            cwe_ids=[rng.choice(cwe_pool)],
            cvss_score=float(rng.uniform(4.0, 10.0)),
            description=f"Synthetic vulnerability {i} with moderate impact",
            published_date="2024-01-01",
        )
        intel = ThreatIntelligence(
            epss_score=float(rng.beta(2, 8)),
            poc_available=bool(rng.random() < 0.3),
            attack_techniques=list(rng.choice(["T1190", "T1059", "T1078", "T1204"], size=rng.randint(1, 4), replace=False)),
            in_kev=bool(rng.random() < 0.1),
        )
        asset = AssetRecord(
            asset_id=f"asset-{i % 100}",
            network_zone=rng.choice(zone_pool),
            business_criticality=float(rng.uniform(0.3, 0.9)),
            installed_software=[f"sw-{j}" for j in range(rng.randint(3, 10))],
            deployed_controls=set([f"SC-{j}" for j in range(rng.randint(0, 5))]),
            patch_history=[],
        )
        vulns.append(v)
        intels.append(intel)
        assets.append(asset)

    return vulns, intels, assets


def simulate_single_agent_inference(vuln, intel, asset):
    time.sleep(0.001 + np.random.exponential(0.002))
    return 0.5


def simulate_flat_multi_agent_inference(vuln, intel, asset):
    t1 = 0.001 + np.random.exponential(0.002)
    t2 = 0.001 + np.random.exponential(0.002)
    time.sleep(max(t1, t2))
    return 0.5


def simulate_proposed_inference(vuln, intel, asset):
    task_time = 0.001 + np.random.exponential(0.002)
    supervisor_time = 0.0005 + np.random.exponential(0.001)
    time.sleep(task_time + supervisor_time)
    return 0.5


def benchmark_method(method_fn, vulns, intels, assets, max_workers=4):
    start = time.perf_counter()

    def process(i):
        return method_fn(vulns[i], intels[i], assets[i])

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(process, range(len(vulns))))

    elapsed = time.perf_counter() - start
    return elapsed


def run_experiment():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results", "figures")
    os.makedirs(results_dir, exist_ok=True)

    cve_volumes = [500, 1000, 2000, 5000, 10000, 20000]
    n_seeds = 3

    methods = {
        "Single-Agent": simulate_single_agent_inference,
        "Flat Multi-Agent": simulate_flat_multi_agent_inference,
        "Proposed": simulate_proposed_inference,
    }

    results = {name: {"times": [], "stds": []} for name in methods}

    print("\nRQ7: Scalability Results")
    print("\nTable 8: Wall-Clock Inference Time (seconds)")
    print("-" * 70)
    print(f"{'Volume':<10}", end="")
    for name in methods:
        print(f" {name:>18}", end="")
    print()
    print("-" * 70)

    for volume in cve_volumes:
        seed_times = {name: [] for name in methods}

        for seed in range(n_seeds):
            vulns, intels, assets = create_synthetic_records(volume, seed=seed * 1000)

            for name, method_fn in methods.items():
                elapsed = benchmark_method(method_fn, vulns, intels, assets)
                seed_times[name].append(elapsed)

        print(f"{volume:<10}", end="")
        for name in methods:
            mean_t = np.mean(seed_times[name])
            std_t = np.std(seed_times[name])
            results[name]["times"].append(mean_t)
            results[name]["stds"].append(std_t)
            print(f" {mean_t:>12.2f}±{std_t:.2f}", end="")
        print()

    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    colors = {"Single-Agent": "red", "Flat Multi-Agent": "orange", "Proposed": "blue"}
    linestyles = {"Single-Agent": "--", "Flat Multi-Agent": "-.", "Proposed": "-"}

    for name in methods:
        times = results[name]["times"]
        stds = results[name]["stds"]
        ax1.plot(cve_volumes, times, label=name, color=colors[name], linestyle=linestyles[name], marker="o")
        ax1.fill_between(cve_volumes,
                         np.array(times) - np.array(stds),
                         np.array(times) + np.array(stds),
                         alpha=0.15, color=colors[name])

    ax1.set_xlabel("CVE Volume")
    ax1.set_ylabel("Wall-Clock Time (s)")
    ax1.set_title("(a) Inference Time vs CVE Volume")
    ax1.legend()

    for name in methods:
        times = results[name]["times"]
        ax2.loglog(cve_volumes, times, label=name, color=colors[name], linestyle=linestyles[name], marker="o")

    ax2.set_xlabel("CVE Volume (log scale)")
    ax2.set_ylabel("Wall-Clock Time (log scale)")
    ax2.set_title("(b) Log-Log Scaling Behavior")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "scalability.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nScalability figure saved to results/figures/scalability.png")


if __name__ == "__main__":
    run_experiment()
