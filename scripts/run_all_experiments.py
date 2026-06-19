import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_experiment(name, module_path):
    print(f"\n{'='*60}")
    print(f"Running: {name}")
    print(f"{'='*60}")

    start = time.perf_counter()
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("exp", module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.run_experiment()
        elapsed = time.perf_counter() - start
        return True, elapsed, None
    except Exception as e:
        elapsed = time.perf_counter() - start
        tb = traceback.format_exc()
        return False, elapsed, str(e)


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exp_dir = os.path.join(base_dir, "experiments")

    experiments = [
        ("RQ1: Risk Assessment Accuracy", os.path.join(exp_dir, "exp_7_1_risk_accuracy.py")),
        ("RQ2: Control Recommendation", os.path.join(exp_dir, "exp_7_2_control_recommendation.py")),
        ("RQ3: Integrity Verification", os.path.join(exp_dir, "exp_7_3_integrity_verification.py")),
        ("RQ4: Non-stationarity Adaptation", os.path.join(exp_dir, "exp_7_4_adaptation.py")),
        ("RQ5: FAIR Reward Calibration", os.path.join(exp_dir, "exp_7_5_fair_calibration.py")),
        ("RQ6: Explanation Quality", os.path.join(exp_dir, "exp_7_6_explanation_quality.py")),
        ("RQ7: Scalability", os.path.join(exp_dir, "exp_7_7_scalability.py")),
        ("Ablation Study", os.path.join(exp_dir, "ablation_study.py")),
        ("Cross-Organization Generalization", os.path.join(exp_dir, "cross_org_generalization.py")),
    ]

    results = []
    total_start = time.perf_counter()

    for name, path in experiments:
        if not os.path.exists(path):
            print(f"SKIP: {name} (file not found: {path})")
            results.append((name, False, 0, "File not found"))
            continue

        success, elapsed, error = run_experiment(name, path)
        results.append((name, success, elapsed, error))

    total_elapsed = time.perf_counter() - total_start

    print(f"\n\n{'='*60}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(f"{'Experiment':<40} {'Status':>8} {'Time':>10}")
    print(f"{'-'*60}")

    for name, success, elapsed, error in results:
        status = "PASS" if success else "FAIL"
        print(f"{name:<40} {status:>8} {elapsed:>8.1f}s")
        if error:
            print(f"  Error: {error[:80]}")

    passed = sum(1 for _, s, _, _ in results if s)
    print(f"{'-'*60}")
    print(f"Total: {passed}/{len(results)} passed in {total_elapsed:.1f}s")

    figures_dir = os.path.join(base_dir, "results", "figures")
    if os.path.exists(figures_dir):
        figures = [f for f in os.listdir(figures_dir) if f.endswith(".png")]
        print(f"\nGenerated figures ({len(figures)}):")
        for fig in sorted(figures):
            fpath = os.path.join(figures_dir, fig)
            size_kb = os.path.getsize(fpath) / 1024
            print(f"  {fig} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
