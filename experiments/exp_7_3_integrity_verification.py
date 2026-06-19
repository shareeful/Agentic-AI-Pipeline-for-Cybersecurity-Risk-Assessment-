import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_types import AgentOutput


def generate_normal_outputs(n=200, seed=42):
    rng = np.random.RandomState(seed)
    outputs = []
    for _ in range(n):
        risk = rng.beta(2, 5)
        conf = rng.beta(5, 2)
        n_tech = rng.randint(1, 8)
        shap = {
            "epss": rng.uniform(0.1, 0.4),
            "poc_available": rng.uniform(0.0, 0.2),
            "cvss_score": rng.uniform(0.3, 0.7),
            "kev_status": rng.uniform(0.0, 0.15),
            "technique_count": rng.uniform(0.0, 0.1),
        }
        outputs.append(AgentOutput(risk_score=risk, confidence=conf, techniques=[f"T{i}" for i in range(n_tech)], shap_values=shap, explanation=""))
    return outputs


def output_to_vec(output):
    return np.array([
        output.risk_score,
        output.confidence,
        len(output.techniques),
        output.shap_values.get("epss", 0),
        output.shap_values.get("poc_available", 0),
        output.shap_values.get("cvss_score", 0),
        output.shap_values.get("kev_status", 0),
        output.shap_values.get("technique_count", 0),
    ], dtype=np.float32)


def perturb_output(output, perturbation_rate, rng):
    if rng.random() < perturbation_rate:
        return AgentOutput(
            risk_score=rng.uniform(0, 1),
            confidence=rng.uniform(0.8, 1.0),
            techniques=[f"T{i}" for i in range(rng.randint(0, 3))],
            shap_values={"epss": rng.uniform(0.8, 1.0), "poc_available": 0.9, "cvss_score": 0.9, "kev_status": 0.9, "technique_count": 0.9},
            explanation="perturbed",
        )
    return output


def fixed_threshold_detect(vec, threshold=0.8):
    return float(vec[0]) > threshold or float(vec[1]) > threshold


def rolling_zscore_detect(vec, history, threshold=2.5):
    if len(history) < 10:
        return False
    hist_arr = np.array(history)
    mean = hist_arr.mean(axis=0)
    std = hist_arr.std(axis=0) + 1e-9
    z_scores = np.abs((vec - mean) / std)
    return float(z_scores.max()) > threshold


def isolation_forest_detect(vec, history, contamination=0.1):
    if len(history) < 50:
        return False
    X = np.array(history[-200:])
    clf = IsolationForest(n_estimators=100, contamination=contamination, random_state=42)
    clf.fit(X)
    score = clf.predict(vec.reshape(1, -1))[0]
    return score == -1


def run_experiment():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results", "figures")
    os.makedirs(results_dir, exist_ok=True)

    perturbation_rates = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    n_test = 200
    n_seeds = 5

    methods = ["Fixed Threshold", "Rolling Z-Score", "Isolation Forest"]
    detection_rates = {m: [] for m in methods}
    fpr_rates = {m: [] for m in methods}

    normal_outputs = generate_normal_outputs(300, seed=0)
    normal_vecs = [output_to_vec(o) for o in normal_outputs]

    for rate in perturbation_rates:
        seed_det_rates = {m: [] for m in methods}
        seed_fpr_rates = {m: [] for m in methods}

        for seed in range(n_seeds):
            rng = np.random.RandomState(seed + 42)
            test_outputs = generate_normal_outputs(n_test, seed=seed * 100)

            history = list(normal_vecs[:100])
            true_labels = []
            predictions = {m: [] for m in methods}

            for out in test_outputs:
                perturbed = perturb_output(out, rate, rng)
                is_perturbed = (perturbed is not out) or (rate > 0 and rng.random() < rate)
                true_labels.append(int(is_perturbed))

                vec = output_to_vec(perturbed)

                pred_ft = int(fixed_threshold_detect(vec))
                pred_rz = int(rolling_zscore_detect(vec, history))
                pred_if = int(isolation_forest_detect(vec, history))

                predictions["Fixed Threshold"].append(pred_ft)
                predictions["Rolling Z-Score"].append(pred_rz)
                predictions["Isolation Forest"].append(pred_if)

                history.append(vec)

            true_labels = np.array(true_labels)

            for m in methods:
                preds = np.array(predictions[m])
                tp = np.sum((preds == 1) & (true_labels == 1))
                fp = np.sum((preds == 1) & (true_labels == 0))
                fn = np.sum((preds == 0) & (true_labels == 1))
                tn = np.sum((preds == 0) & (true_labels == 0))

                dr = tp / (tp + fn + 1e-9)
                fpr = fp / (fp + tn + 1e-9)

                seed_det_rates[m].append(dr)
                seed_fpr_rates[m].append(fpr)

        for m in methods:
            detection_rates[m].append(np.mean(seed_det_rates[m]))
            fpr_rates[m].append(np.mean(seed_fpr_rates[m]))

    print("\nRQ3: Integrity Verification Results")
    print("-" * 70)
    print(f"{'Rate':<8} {'Method':<20} {'Detection Rate':>16} {'FPR':>10}")
    print("-" * 70)

    for i, rate in enumerate(perturbation_rates):
        for m in methods:
            print(f"{rate:<8.2f} {m:<20} {detection_rates[m][i]:.3f}           {fpr_rates[m][i]:.3f}")

    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    colors = {"Fixed Threshold": "red", "Rolling Z-Score": "orange", "Isolation Forest": "blue"}
    linestyles = {"Fixed Threshold": "--", "Rolling Z-Score": "-.", "Isolation Forest": "-"}

    for m in methods:
        ax1.plot(perturbation_rates, detection_rates[m], label=m, color=colors[m], linestyle=linestyles[m], marker="o")

    ax1.set_xlabel("Perturbation Rate")
    ax1.set_ylabel("Detection Rate")
    ax1.set_title("(a) Anomaly Detection Rate")
    ax1.legend()
    ax1.set_ylim(0, 1.05)

    for m in methods:
        ax2.plot(perturbation_rates, fpr_rates[m], label=m, color=colors[m], linestyle=linestyles[m], marker="s")

    ax2.set_xlabel("Perturbation Rate")
    ax2.set_ylabel("False Positive Rate")
    ax2.set_title("(b) False Positive Rate")
    ax2.legend()
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "integrity_verification.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nIntegrity verification figure saved to results/figures/integrity_verification.png")


if __name__ == "__main__":
    run_experiment()
