import json
import re
import numpy as np
from collections import deque
from typing import Optional
from src.data_types import VulnerabilityRecord, ThreatIntelligence, AssetRecord, AgentOutput, JointAction, PipelineResult
from src.bandit_policies import SlidingWindowUCBPolicy


def _c_factor(n: int) -> float:
    if n <= 1:
        return 1.0
    import math
    return 2.0 * (math.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n


class SupervisorAgent:
    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.2", lora_path: Optional[str] = None, device: str = "cuda", kg=None):
        self.model_name = model_name
        self.lora_path = lora_path
        self.device = device
        self.kg = kg
        self.model = None
        self.tokenizer = None
        self.policy = SlidingWindowUCBPolicy(n_arms=4, window_size=80)
        self.action_arms = ["patch", "compensate", "defer", "accept"]
        self.anomaly_detectors = {}
        self.output_windows = {"vulnerability": deque(maxlen=200), "contextual": deque(maxlen=200)}
        self._load_model()

    def _load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device,
        )

        if self.lora_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.lora_path)

    def verify_integrity(self, output: AgentOutput, agent_name: str) -> tuple:
        from sklearn.ensemble import IsolationForest

        if agent_name == "vulnerability":
            from src.vulnerability_agent import VulnerabilityAgent
            vec = np.array([output.risk_score, output.confidence, len(output.techniques)] +
                          [output.shap_values.get(k, 0.0) for k in ["epss", "poc_available", "cvss_score", "kev_status", "technique_count"]], dtype=np.float32)
        else:
            vec = np.array([output.risk_score, output.confidence, output.shap_values.get("regression_risk", 0.0)] +
                          [output.shap_values.get(k, 0.0) for k in ["network_zone", "business_criticality", "software_overlap", "deployed_controls"]], dtype=np.float32)

        window = self.output_windows[agent_name]
        window.append(vec)

        if len(window) < 50:
            return False, 0.0

        X = np.array(list(window))

        if agent_name not in self.anomaly_detectors or len(window) % 50 == 0:
            detector = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
            detector.fit(X[:-1])
            self.anomaly_detectors[agent_name] = detector

        detector = self.anomaly_detectors[agent_name]
        raw_score = detector.score_samples(vec.reshape(1, -1))[0]
        n = len(window)
        c_n = _c_factor(n)
        avg_path = -raw_score * c_n
        anomaly_score = 2.0 ** (-avg_path / c_n)

        delta = 0.65
        is_anomalous = bool(anomaly_score > delta)

        return is_anomalous, float(anomaly_score)

    def synthesize(self, va_output: AgentOutput, ca_output: AgentOutput) -> tuple:
        c_va = va_output.confidence
        c_ca = ca_output.confidence

        r_va = va_output.risk_score
        exp_ca = ca_output.risk_score
        regression_risk = ca_output.shap_values.get("regression_risk", 0.0)

        r_joint = (c_va * r_va + c_ca * exp_ca) / (c_va + c_ca + 1e-9)
        r_adj = r_joint * (1.0 - 0.4 * regression_risk)

        return float(r_joint), float(r_adj)

    def select_action(self, r_adj: float, state_features: dict) -> str:
        arm_id = self.policy.select_arm(state_features)
        return self.action_arms[arm_id]

    def recommend_controls(self, vuln: VulnerabilityRecord, intel: ThreatIntelligence, asset: AssetRecord, va_output: AgentOutput, k: int = 5) -> list:
        if self.kg is None:
            return []

        graph_controls = self.kg.traverse_to_controls(vuln.cwe_ids, va_output.techniques)

        query = f"{vuln.description} {' '.join(va_output.techniques)} {vuln.cve_id}"
        dense_controls = self.kg.dense_retrieve(query, top_k=20)
        dense_nist = [c for c in dense_controls if self.kg.graph.nodes.get(c, {}).get("node_type") == "NIST"]

        candidates = list(set(graph_controls + dense_nist))
        candidates = [c for c in candidates if c not in asset.deployed_controls]

        residual_techniques = set(va_output.techniques)
        for ctrl in asset.deployed_controls:
            mitigated = self.kg.get_mitigated_techniques(ctrl)
            residual_techniques -= mitigated

        selected = self.kg.greedy_set_cover(candidates, residual_techniques, k)

        if len(selected) < k:
            for c in candidates:
                if c not in selected and len(selected) < k:
                    selected.append(c)

        return selected[:k]

    def explain(self, va_output: AgentOutput, ca_output: AgentOutput, action: str, controls: list, flags: dict) -> tuple:
        import torch

        prompt = (
            f"<s>[INST] You are a cybersecurity expert generating decision explanations.\n\n"
            f"Risk Score: {va_output.risk_score:.3f}, Exposure Score: {ca_output.risk_score:.3f}\n"
            f"Confidence: VA={va_output.confidence:.2f}, CA={ca_output.confidence:.2f}\n"
            f"Action: {action}\n"
            f"Controls: {', '.join(controls)}\n"
            f"Integrity Flags: {flags}\n"
            f"Attack Techniques: {', '.join(va_output.techniques[:5])}\n\n"
            f"Generate a JSON response with two keys:\n"
            f"- technical: detailed technical explanation for security engineers (3-4 sentences)\n"
            f"- lay: plain English explanation for executives (2-3 sentences)\n\n"
            f"JSON: [/INST]"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=400,
                temperature=0.3,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        try:
            start = generated.find("{")
            end = generated.rfind("}") + 1
            if start != -1 and end > start:
                parsed = json.loads(generated[start:end])
                return parsed.get("technical", generated[:300]), parsed.get("lay", generated[:150])
        except (json.JSONDecodeError, ValueError):
            pass

        tech = f"Vulnerability {va_output.risk_score:.2f} risk with {len(va_output.techniques)} attack vectors. Action: {action}. Controls: {', '.join(controls[:3])}."
        lay = f"This vulnerability poses a {action} risk. Recommended action: {action}."

        return tech, lay

    def update_policy(self, arm: int, reward: float):
        self.policy.update(arm, reward)

    def infer(self, vuln: VulnerabilityRecord, asset: AssetRecord, intel: ThreatIntelligence, baseline: set) -> PipelineResult:
        from src.vulnerability_agent import VulnerabilityAgent
        from src.contextual_awareness_agent import ContextualAwarenessAgent

        raise NotImplementedError("Use HierarchicalPipeline.run() instead")
