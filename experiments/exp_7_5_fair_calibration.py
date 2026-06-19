import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.fairguard import FAIRReward
from src.data_types import AssetRecord
from src.metrics import compute_calibration_error


def generate_test_instances(n=220, seed=42):
    rng = np.random.RandomState(seed)
    instances = []
    for i in range(n):
        asset = AssetRecord(
            asset_id=f"asset-{i}",
            network_zone=rng.choice(["internet-facing", "dmz", "internal"]),
            business_criticality=float(rng.uniform(0.2, 1.0)),
            installed_software=[f"sw-{j}" for j in range(rng.randint(1, 10))],
            deployed_controls=set([f"AC-{j}" for j in range(rng.randint(0, 5))]),
            patch_history=[f"2024-{k:02d}-01" for k in range(1, rng.randint(2, 12))],
        )
        epss = float(rng.beta(2, 8))
        exposure = float(rng.uniform(0.1, 0.9))
        action = rng.choice(["patch", "compensate", "defer", "accept"])
        n_controls = rng.randint(1, 6)
        controls = [f"SC-{j}" for j in range(n_controls)]
        n_techniques = rng.randint(1, 5)
        techniques = [f"T{1000+j}" for j in range(n_techniques)]
        instances.append({
            "asset": asset,
            "epss": epss,
            "exposure": exposure,
            "action": action,
            "controls": controls,
            "techniques": techniques,
        })
    return instances


def compute_heuristic_reward(epss, exposure, action, controls, asset):
    risk_score = 0.4 * epss + 0.3 * exposure + 0.3 * asset.business_criticality
    action_weight = {"patch": 0.9, "compensate": 0.6, "defer": 0.3, "accept": 0.1}[action]
    control_benefit = min(len(controls) * 0.1, 0.5)
    return float(risk_score * action_weight * (1 + control_benefit))


def run_experiment():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results", "figures")
    os.makedirs(results_dir, exist_ok=True)

    fair = FAIRReward(kappa=0.1, beta_p=0.2, base_loss_value=1.0)
    instances = generate_test_instances(220, seed=42)

    fair_predicted = []
    heuristic_predicted = []
    realized_reductions = []

    rng = np.random.RandomState(99)

    for inst in instances:
        asset = inst["asset"]
        epss = inst["epss"]
        exposure = inst["exposure"]
        action = inst["action"]
        controls = inst["controls"]
        techniques = inst["techniques"]

        d3fend_effectiveness = {}
        for c in controls:
            for t in techniques:
                d3fend_effectiveness[(c, t)] = float(rng.uniform(0.2, 0.5))

        state = {"epss_score": epss, "asset": asset}
        fair_r = fair.compute_reward(state, action, controls, techniques, exposure, d3fend_effectiveness)
        fair_predicted.append(fair_r)

        heuristic_r = compute_heuristic_reward(epss, exposure, action, controls, asset)
        heuristic_predicted.append(heuristic_r)

        lef_pre = fair.compute_lef_pre(epss, exposure)
        lef_post = fair.compute_lef_post(lef_pre, controls, techniques, d3fend_effectiveness)
        lm = fair.compute_loss_magnitude(asset, action)
        realized = (lef_pre - lef_post) * lm * (1 + rng.normal(0, 0.05))
        realized_reductions.append(realized)

    fair_predicted = np.array(fair_predicted)
    heuristic_predicted = np.array(heuristic_predicted)
    realized_reductions = np.array(realized_reductions)

    fair_cal_err = compute_calibration_error(fair_predicted, realized_reductions)
    heuristic_cal_err = compute_calibration_error(heuristic_predicted, realized_reductions)

    print("\nRQ5: FAIR Reward Calibration Results")
    print(f"FAIR Calibration Error (MAD):      {fair_cal_err:.4f}")
    print(f"Heuristic Calibration Error (MAD): {heuristic_cal_err:.4f}")
    print(f"Coverage approximation ratio:      {fair.coverage_approximation_ratio():.4f}")

    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.scatter(realized_reductions, fair_predicted, alpha=0.4, color="blue", s=20, label="FAIR")
    max_val = max(realized_reductions.max(), fair_predicted.max())
    min_val = min(realized_reductions.min(), fair_predicted.min())
    ax1.plot([min_val, max_val], [min_val, max_val], "k--", alpha=0.7, label="Perfect Calibration")
    ax1.set_xlabel("Realized Loss Reduction")
    ax1.set_ylabel("Predicted FAIR Reward")
    ax1.set_title(f"(a) FAIR Calibration (MAD={fair_cal_err:.3f})")
    ax1.legend()

    ax2.scatter(realized_reductions, heuristic_predicted, alpha=0.4, color="red", s=20, label="Heuristic")
    ax2.plot([min_val, max_val], [min_val, max_val], "k--", alpha=0.7, label="Perfect Calibration")
    ax2.set_xlabel("Realized Loss Reduction")
    ax2.set_ylabel("Predicted Heuristic Reward")
    ax2.set_title(f"(b) Heuristic Calibration (MAD={heuristic_cal_err:.3f})")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fair_calibration.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nFAIR calibration figure saved to results/figures/fair_calibration.png")


if __name__ == "__main__":
    run_experiment()
