import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from src.data_types import VulnerabilityRecord, ThreatIntelligence, AssetRecord, AgentOutput, JointAction, PipelineResult
from src.fairguard import FAIRReward


class HierarchicalPipeline:
    def __init__(self, va_agent, ca_agent, supervisor_agent, kg, fair_reward: FAIRReward, device: str = "cuda"):
        self.va_agent = va_agent
        self.ca_agent = ca_agent
        self.supervisor = supervisor_agent
        self.kg = kg
        self.fair_reward = fair_reward
        self.device = device

    def _run_va(self, vuln: VulnerabilityRecord, intel: ThreatIntelligence) -> AgentOutput:
        return self.va_agent.assess(vuln, intel)

    def _run_ca(self, vuln: VulnerabilityRecord, asset: AssetRecord) -> AgentOutput:
        return self.ca_agent.assess(vuln, asset)

    def run(self, vuln: VulnerabilityRecord, asset: AssetRecord, intel: ThreatIntelligence, baseline: set) -> PipelineResult:
        if vuln.cvss_score < 0.0 or vuln.cvss_score > 10.0:
            raise ValueError(f"Invalid CVSS score: {vuln.cvss_score}")
        if not (0.0 <= intel.epss_score <= 1.0):
            raise ValueError(f"Invalid EPSS score: {intel.epss_score}")

        with ThreadPoolExecutor(max_workers=2) as executor:
            va_future = executor.submit(self._run_va, vuln, intel)
            ca_future = executor.submit(self._run_ca, vuln, asset)

            va_output = va_future.result()
            ca_output = ca_future.result()

        va_anomalous, va_score = self.supervisor.verify_integrity(va_output, "vulnerability")
        ca_anomalous, ca_score = self.supervisor.verify_integrity(ca_output, "contextual")

        integrity_flags = {
            "va_anomalous": va_anomalous,
            "va_score": va_score,
            "ca_anomalous": ca_anomalous,
            "ca_score": ca_score,
        }

        if va_anomalous:
            va_output = AgentOutput(
                risk_score=min(vuln.cvss_score / 10.0, 1.0),
                confidence=0.3,
                techniques=intel.attack_techniques,
                shap_values={"cvss_score": vuln.cvss_score / 10.0},
                explanation="Fallback: anomaly detected in VA output",
            )

        if ca_anomalous:
            zone_factor = {"internet-facing": 0.8, "dmz": 0.5, "internal": 0.3}.get(asset.network_zone, 0.5)
            ca_output = AgentOutput(
                risk_score=zone_factor * asset.business_criticality,
                confidence=0.3,
                techniques=[],
                shap_values={"business_criticality": asset.business_criticality},
                explanation="Fallback: anomaly detected in CA output",
            )

        r_joint, r_adj = self.supervisor.synthesize(va_output, ca_output)

        state_features = {
            "r_adj": r_adj,
            "cvss": vuln.cvss_score,
            "epss": intel.epss_score,
            "criticality": asset.business_criticality,
        }
        action_str = self.supervisor.select_action(r_adj, state_features)

        controls = self.supervisor.recommend_controls(vuln, intel, asset, va_output, k=5)

        tech_explanation, lay_explanation = self.supervisor.explain(va_output, ca_output, action_str, controls, integrity_flags)

        joint_action = JointAction(
            mitigation=action_str,
            controls=controls,
            joint_risk=r_joint,
            adjusted_risk=r_adj,
        )

        return PipelineResult(
            action=joint_action,
            tech_explanation=tech_explanation,
            lay_explanation=lay_explanation,
            integrity_flags=integrity_flags,
        )

    def batch_run(self, pairs: list, max_workers: int = 4) -> list:
        results = []

        def process_pair(pair):
            if len(pair) == 4:
                vuln, asset, intel, baseline = pair
            else:
                vuln, asset, intel = pair[:3]
                baseline = set()
            return self.run(vuln, asset, intel, baseline)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_pair, pair): i for i, pair in enumerate(pairs)}
            ordered = [None] * len(pairs)
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    ordered[idx] = future.result()
                except Exception as e:
                    ordered[idx] = None

        return ordered

    def update_policies(self, result: PipelineResult, reward: float):
        c_va = 0.7
        c_ca = 0.3

        r_va, r_ca = self.fair_reward.assign_credit(reward, c_va, c_ca)

        action_arm_map = {"patch": 0, "compensate": 1, "defer": 2, "accept": 3}
        action_arm = action_arm_map.get(result.action.mitigation, 0)

        self.supervisor.update_policy(action_arm, max(0.0, min(1.0, reward)))
