import numpy as np
from scipy import stats


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5,
    }


def compute_map_at_k(recommended: list, ground_truth: list, k: int) -> float:
    aps = []
    for rec_list, gt_set in zip(recommended, ground_truth):
        rec_k = rec_list[:k]
        if not gt_set:
            continue
        hits = 0
        precision_sum = 0.0
        for i, item in enumerate(rec_k):
            if item in gt_set:
                hits += 1
                precision_sum += hits / (i + 1)
        ap = precision_sum / min(len(gt_set), k)
        aps.append(ap)

    return float(np.mean(aps)) if aps else 0.0


def compute_precision_recall_at_k(recommended: list, ground_truth: list, k: int) -> tuple:
    precisions = []
    recalls = []

    for rec_list, gt_set in zip(recommended, ground_truth):
        rec_k = set(rec_list[:k])
        if not gt_set:
            continue
        hits = len(rec_k & gt_set)
        precisions.append(hits / k if k > 0 else 0.0)
        recalls.append(hits / len(gt_set))

    p = float(np.mean(precisions)) if precisions else 0.0
    r = float(np.mean(recalls)) if recalls else 0.0
    return p, r


def compute_residual_coverage(controls: list, residual_techniques: set, kg) -> float:
    if not residual_techniques:
        return 1.0

    covered = set()
    for c in controls:
        mitigated = kg.get_mitigated_techniques(c)
        covered |= mitigated

    intersection = covered & residual_techniques
    return len(intersection) / len(residual_techniques)


def compute_calibration_error(predicted_reductions: np.ndarray, realized_reductions: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted_reductions - realized_reductions)))


def wilcoxon_test(scores_a: np.ndarray, scores_b: np.ndarray) -> tuple:
    diff = np.array(scores_a) - np.array(scores_b)
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 0.0, 1.0
    stat, p_value = stats.wilcoxon(diff)
    return float(stat), float(p_value)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.array(x)
    y = np.array(y)

    n_x = len(x)
    n_y = len(y)

    dominance = 0
    for xi in x:
        for yj in y:
            if xi > yj:
                dominance += 1
            elif xi < yj:
                dominance -= 1

    return float(dominance / (n_x * n_y))


def bootstrap_ci(scores: np.ndarray, n_iter: int = 1000, confidence: float = 0.95) -> tuple:
    scores = np.array(scores)
    n = len(scores)

    boot_means = np.array([np.mean(np.random.choice(scores, size=n, replace=True)) for _ in range(n_iter)])

    alpha = 1.0 - confidence
    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

    return lower, upper
