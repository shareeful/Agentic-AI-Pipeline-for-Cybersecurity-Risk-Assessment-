import numpy as np
from typing import Optional
from src.data_types import VulnerabilityRecord, ThreatIntelligence, AssetRecord, AgentOutput, JointAction, PipelineResult


class CVSSOnlyBaseline:
    def __init__(self, threshold: float = 7.0):
        self.threshold = threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        cvss_scores = X[:, 0]
        return (cvss_scores >= self.threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        cvss_scores = X[:, 0]
        probs = cvss_scores / 10.0
        return np.column_stack([1 - probs, probs])

    def rank_vulnerabilities(self, vulns: list) -> list:
        return sorted(vulns, key=lambda v: v.cvss_score, reverse=True)


class XGBoostBaseline:
    def __init__(self):
        from xgboost import XGBClassifier
        self.model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
            use_label_encoder=False,
        )
        self.fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


class SingleAgentBaseline:
    def __init__(self, model_name: str = "meta-llama/Llama-3.1-8B-Instruct", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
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

    def run(self, vuln: VulnerabilityRecord, asset: AssetRecord, intel: ThreatIntelligence, baseline: set) -> PipelineResult:
        import json
        import torch

        prompt = (
            f"<s>[INST] Assess the cybersecurity risk of this CVE for this asset and recommend an action.\n"
            f"CVE: {vuln.cve_id}, CVSS: {vuln.cvss_score}, EPSS: {intel.epss_score}\n"
            f"Asset: {asset.asset_id}, Zone: {asset.network_zone}, Criticality: {asset.business_criticality}\n"
            f"Respond with JSON: {{risk_score: float, action: patch|compensate|defer|accept, explanation: str}} [/INST]"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.1,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        try:
            start = generated.find("{")
            end = generated.rfind("}") + 1
            parsed = json.loads(generated[start:end])
        except Exception:
            parsed = {}

        risk_score = float(parsed.get("risk_score", vuln.cvss_score / 10.0))
        action_str = parsed.get("action", "defer")
        explanation = parsed.get("explanation", generated[:200])

        valid_actions = {"patch", "compensate", "defer", "accept"}
        if action_str not in valid_actions:
            action_str = "defer"

        return PipelineResult(
            action=JointAction(
                mitigation=action_str,
                controls=[],
                joint_risk=risk_score,
                adjusted_risk=risk_score,
            ),
            tech_explanation=explanation,
            lay_explanation=explanation,
            integrity_flags={},
        )


class FlatMultiAgentBaseline:
    def __init__(self, model_name: str = "meta-llama/Llama-3.1-8B-Instruct", device: str = "cuda"):
        from src.vulnerability_agent import VulnerabilityAgent
        from src.contextual_awareness_agent import ContextualAwarenessAgent

        self.va = VulnerabilityAgent(model_name=model_name, device=device)
        self.ca = ContextualAwarenessAgent(model_name=model_name, device=device)

    def run(self, vuln: VulnerabilityRecord, asset: AssetRecord, intel: ThreatIntelligence, baseline: set) -> PipelineResult:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as executor:
            va_future = executor.submit(self.va.assess, vuln, intel)
            ca_future = executor.submit(self.ca.assess, vuln, asset)
            va_output = va_future.result()
            ca_output = ca_future.result()

        avg_risk = (va_output.risk_score + ca_output.risk_score) / 2.0
        action_str = "patch" if avg_risk > 0.7 else "compensate" if avg_risk > 0.5 else "defer" if avg_risk > 0.3 else "accept"

        return PipelineResult(
            action=JointAction(
                mitigation=action_str,
                controls=[],
                joint_risk=avg_risk,
                adjusted_risk=avg_risk,
            ),
            tech_explanation=f"Average risk: {avg_risk:.3f}",
            lay_explanation=f"Risk level: {'high' if avg_risk > 0.5 else 'low'}",
            integrity_flags={},
        )
