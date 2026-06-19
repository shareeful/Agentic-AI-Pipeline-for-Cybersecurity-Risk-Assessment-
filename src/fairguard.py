import math
import numpy as np
from src.data_types import AssetRecord


class FAIRReward:
    def __init__(self, kappa: float = 0.1, beta_p: float = 0.2, base_loss_value: float = 1.0):
        self.kappa = kappa
        self.beta_p = beta_p
        self.base_loss_value = base_loss_value
        self.control_deployment_costs = {}
        self.default_control_cost = 0.05

    def compute_lef_pre(self, epss: float, exposure: float) -> float:
        return float(epss * exposure)

    def compute_lef_post(self, lef_pre: float, controls: list, attack_techniques: list, d3fend_effectiveness: dict) -> float:
        if not controls or not attack_techniques:
            return lef_pre

        residual_factor = 1.0
        for control_id in controls:
            for technique_id in attack_techniques:
                eff = d3fend_effectiveness.get((control_id, technique_id), 0.0)
                if eff > 0:
                    residual_factor *= (1.0 - eff)

        return lef_pre * residual_factor

    def compute_loss_magnitude(self, asset: AssetRecord, action: str) -> float:
        disruption_cost = 0.1 if action == "patch" else 0.0
        lm = asset.business_criticality * self.base_loss_value + disruption_cost
        return float(lm)

    def compute_impl_cost(self, controls: list) -> float:
        total = 0.0
        for c in controls:
            total += self.control_deployment_costs.get(c, self.default_control_cost)
        return total

    def compute_reward(self, state, action: str, controls: list, attack_techniques: list, exposure: float, d3fend_effectiveness: dict) -> float:
        epss = getattr(state, "epss_score", None)
        if epss is None:
            from src.data_types import ThreatIntelligence
            epss = state.get("epss_score", 0.1) if isinstance(state, dict) else 0.1

        asset = state.get("asset") if isinstance(state, dict) else state

        lef_pre = self.compute_lef_pre(epss, exposure)
        lef_post = self.compute_lef_post(lef_pre, controls, attack_techniques, d3fend_effectiveness)

        if hasattr(asset, "business_criticality"):
            lm = self.compute_loss_magnitude(asset, action)
        else:
            lm = float(asset.get("business_criticality", 0.5)) * self.base_loss_value

        impl_cost = self.compute_impl_cost(controls)
        disruption_indicator = 1.0 if action == "patch" else 0.0

        reward = (lef_pre - lef_post) * lm - self.kappa * impl_cost - self.beta_p * disruption_indicator

        return float(reward)

    def assign_credit(self, total_reward: float, c_va: float, c_ca: float) -> tuple:
        total_conf = c_va + c_ca + 1e-9
        r_va = (c_va / total_conf) * total_reward
        r_ca = (c_ca / total_conf) * total_reward

        assert abs(r_va + r_ca - total_reward) < 1e-5, f"Credit assignment mismatch: {r_va + r_ca} != {total_reward}"

        return float(r_va), float(r_ca)

    def calibration_bound(self, epss_error: float, loss_max: float) -> float:
        return float(epss_error * loss_max)

    def coverage_approximation_ratio(self) -> float:
        return 1.0 - 1.0 / math.e
