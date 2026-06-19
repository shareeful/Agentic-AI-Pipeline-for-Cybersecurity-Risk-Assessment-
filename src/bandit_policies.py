import numpy as np
from collections import deque
from typing import Optional


class ThompsonSamplingPolicy:
    def __init__(self, n_arms: int = 16):
        self.n_arms = n_arms
        self.alphas = {i: 1.0 for i in range(n_arms)}
        self.betas = {i: 1.0 for i in range(n_arms)}

    def select_arm(self, features: dict) -> int:
        samples = {k: np.random.beta(self.alphas[k], self.betas[k]) for k in range(self.n_arms)}
        return max(samples, key=samples.get)

    def update(self, arm_id: int, reward: float):
        reward_clipped = float(np.clip(reward, 0.0, 1.0))
        self.alphas[arm_id] += reward_clipped
        self.betas[arm_id] += 1.0 - reward_clipped

    def get_state(self) -> dict:
        return {"alphas": dict(self.alphas), "betas": dict(self.betas)}


class DiscountedUCBPolicy:
    def __init__(self, n_arms: int = 9, gamma: float = 0.85):
        self.n_arms = n_arms
        self.gamma = gamma
        self.disc_counts = {i: 0.0 for i in range(n_arms)}
        self.disc_rewards = {i: 0.0 for i in range(n_arms)}
        self.total_disc_count = 0.0
        self.t = 0

    def select_arm(self, features: dict) -> int:
        self.t += 1
        unplayed = [k for k in range(self.n_arms) if self.disc_counts[k] == 0.0]
        if unplayed:
            return unplayed[0]

        total = sum(self.disc_counts[k] for k in range(self.n_arms))
        scores = {}
        for k in range(self.n_arms):
            if self.disc_counts[k] > 0:
                mu_hat = self.disc_rewards[k] / self.disc_counts[k]
                ucb_term = np.sqrt(2.0 * np.log(max(total, 1.0)) / self.disc_counts[k])
                scores[k] = mu_hat + ucb_term
            else:
                scores[k] = float("inf")
        return max(scores, key=scores.get)

    def update(self, arm: int, reward: float):
        for k in range(self.n_arms):
            self.disc_counts[k] *= self.gamma
            self.disc_rewards[k] *= self.gamma
        self.disc_counts[arm] += 1.0
        self.disc_rewards[arm] += float(np.clip(reward, 0.0, 1.0))

    def get_state(self) -> dict:
        return {
            "disc_counts": dict(self.disc_counts),
            "disc_rewards": dict(self.disc_rewards),
            "t": self.t
        }


class SlidingWindowUCBPolicy:
    def __init__(self, n_arms: int = 4, window_size: int = 80):
        self.n_arms = n_arms
        self.window_size = window_size
        self.window = deque(maxlen=window_size)
        self.t = 0

    def _compute_stats(self) -> tuple[dict, dict]:
        counts = {k: 0 for k in range(self.n_arms)}
        rewards = {k: 0.0 for k in range(self.n_arms)}
        for arm, reward in self.window:
            counts[arm] += 1
            rewards[arm] += reward
        return counts, rewards

    def select_arm(self, features: dict) -> int:
        self.t += 1
        counts, rewards = self._compute_stats()

        unplayed = [k for k in range(self.n_arms) if counts[k] == 0]
        if unplayed:
            return unplayed[0]

        tau = len(self.window)
        scores = {}
        for k in range(self.n_arms):
            mu_hat = rewards[k] / counts[k]
            ucb_term = np.sqrt(2.0 * np.log(tau) / counts[k])
            scores[k] = mu_hat + ucb_term
        return max(scores, key=scores.get)

    def update(self, arm: int, reward: float):
        self.window.append((arm, float(np.clip(reward, 0.0, 1.0))))

    def get_state(self) -> dict:
        counts, rewards = self._compute_stats()
        return {"counts": counts, "rewards": rewards, "window_size": len(self.window)}
