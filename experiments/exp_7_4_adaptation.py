import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bandit_policies import ThompsonSamplingPolicy, DiscountedUCBPolicy, SlidingWindowUCBPolicy


def generate_arm_rewards(n_arms, n_cycles, shift_cycle, seed):
    rng = np.random.RandomState(seed)

    base_rewards = rng.uniform(0.3, 0.7, n_arms)

    rewards_over_time = []
    for t in range(n_cycles):
        if t < shift_cycle:
            arm_rewards = base_rewards + rng.normal(0, 0.05, n_arms)
        else:
            shifted = base_rewards.copy()
            shifted[0] = 0.9
            shifted[1] = 0.85
            shifted[2] = 0.2
            shifted[3] = 0.15
            arm_rewards = shifted + rng.normal(0, 0.05, n_arms)
        rewards_over_time.append(np.clip(arm_rewards, 0, 1))

    return rewards_over_time


def run_static_baseline(n_arms, rewards_over_time):
    best_arm = np.argmax(np.mean(rewards_over_time[:200], axis=0))
    cumulative = []
    total = 0
    for t, arm_rewards in enumerate(rewards_over_time):
        total += arm_rewards[best_arm]
        cumulative.append(total / (t + 1))
    return np.array(cumulative)


def run_policy(policy, rewards_over_time):
    cumulative = []
    total = 0
    for t, arm_rewards in enumerate(rewards_over_time):
        arm = policy.select_arm({})
        reward = float(arm_rewards[arm])
        policy.update(arm, reward)
        total += reward
        cumulative.append(total / (t + 1))
    return np.array(cumulative)


def run_experiment():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results", "figures")
    os.makedirs(results_dir, exist_ok=True)

    n_arms = 4
    n_cycles = 500
    shift_cycle = 200
    seeds = [42, 123, 456, 789, 1337]

    method_results = {
        "Thompson Sampling": [],
        "Discounted UCB": [],
        "SW-UCB": [],
        "Static Baseline": [],
    }

    for seed in seeds:
        np.random.seed(seed)
        rewards_over_time = generate_arm_rewards(n_arms, n_cycles, shift_cycle, seed)

        ts_policy = ThompsonSamplingPolicy(n_arms=n_arms)
        method_results["Thompson Sampling"].append(run_policy(ts_policy, rewards_over_time))

        ducb_policy = DiscountedUCBPolicy(n_arms=n_arms, gamma=0.85)
        method_results["Discounted UCB"].append(run_policy(ducb_policy, rewards_over_time))

        swucb_policy = SlidingWindowUCBPolicy(n_arms=n_arms, window_size=80)
        method_results["SW-UCB"].append(run_policy(swucb_policy, rewards_over_time))

        method_results["Static Baseline"].append(run_static_baseline(n_arms, rewards_over_time))

    print("\nRQ4: Non-stationarity Adaptation Results")
    print("\nTable 7: Cumulative Reward (Mean ± Std)")
    print("-" * 60)

    post_shift_results = {}
    for name, results_list in method_results.items():
        results_arr = np.array(results_list)
        pre_mean = np.mean(results_arr[:, :shift_cycle])
        post_mean = np.mean(results_arr[:, shift_cycle:])
        pre_std = np.std(results_arr[:, :shift_cycle].mean(axis=1))
        post_std = np.std(results_arr[:, shift_cycle:].mean(axis=1))
        post_shift_results[name] = (post_mean, post_std)
        print(f"{name:<20}: Pre-shift {pre_mean:.3f}±{pre_std:.3f}, Post-shift {post_mean:.3f}±{post_std:.3f}")

    sns.set_style("whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    colors = {
        "Thompson Sampling": "green",
        "Discounted UCB": "orange",
        "SW-UCB": "blue",
        "Static Baseline": "red",
    }

    t = np.arange(n_cycles)

    for name, results_list in method_results.items():
        results_arr = np.array(results_list)
        mean = results_arr.mean(axis=0)
        std = results_arr.std(axis=0)
        ax1.plot(t, mean, label=name, color=colors[name])
        ax1.fill_between(t, mean - std, mean + std, alpha=0.2, color=colors[name])

    ax1.axvline(x=shift_cycle, color="black", linestyle="--", alpha=0.7, label="Threat Shift")
    ax1.set_xlabel("Decision Cycle")
    ax1.set_ylabel("Average Reward")
    ax1.set_title("(a) Cumulative Average Reward")
    ax1.legend(fontsize=8)

    names_list = list(post_shift_results.keys())
    means = [post_shift_results[n][0] for n in names_list]
    stds = [post_shift_results[n][1] for n in names_list]
    bar_colors = [colors[n] for n in names_list]

    ax2.bar(names_list, means, yerr=stds, color=bar_colors, capsize=5, alpha=0.8)
    ax2.set_ylabel("Average Reward (Post-Shift)")
    ax2.set_title("(b) Post-Shift Performance")
    ax2.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "bandit_adaptation.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nBandit adaptation figure saved to results/figures/bandit_adaptation.png")


if __name__ == "__main__":
    run_experiment()
