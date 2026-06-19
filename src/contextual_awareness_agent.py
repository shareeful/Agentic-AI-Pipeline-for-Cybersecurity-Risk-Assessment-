import json
import re
import numpy as np
from typing import Optional
from src.data_types import VulnerabilityRecord, AssetRecord, AgentOutput
from src.bandit_policies import DiscountedUCBPolicy


ZONE_TYPES = {"internet-facing": 0, "dmz": 1, "internal": 2}
CRITICALITY_BUCKETS = [0.33, 0.66]


def _zone_index(zone: str) -> int:
    return ZONE_TYPES.get(zone.lower(), 2)


def _criticality_bucket(criticality: float) -> int:
    if criticality < CRITICALITY_BUCKETS[0]:
        return 0
    elif criticality < CRITICALITY_BUCKETS[1]:
        return 1
    else:
        return 2


class ContextualAwarenessAgent:
    def __init__(self, model_name: str = "meta-llama/Llama-3.1-8B-Instruct", lora_path: Optional[str] = None, device: str = "cuda"):
        self.model_name = model_name
        self.lora_path = lora_path
        self.device = device
        self.model = None
        self.tokenizer = None
        self.policy = DiscountedUCBPolicy(n_arms=9, gamma=0.85)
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

    def _build_prompt(self, vuln: VulnerabilityRecord, asset: AssetRecord) -> str:
        return (
            f"You are a contextual cybersecurity awareness AI. Analyze the exposure risk of this asset to the given vulnerability.\n\n"
            f"CVE ID: {vuln.cve_id}\n"
            f"CVSS Score: {vuln.cvss_score}\n"
            f"Asset ID: {asset.asset_id}\n"
            f"Network Zone: {asset.network_zone}\n"
            f"Business Criticality: {asset.business_criticality}\n"
            f"Installed Software: {', '.join(asset.installed_software[:10])}\n"
            f"Deployed Controls: {', '.join(list(asset.deployed_controls)[:10])}\n"
            f"Patch History Entries: {len(asset.patch_history)}\n\n"
            f"Respond with a JSON object containing:\n"
            f"- exposure_score: float 0-1 representing asset exposure\n"
            f"- regression_risk: float 0-1 representing risk of security regression\n"
            f"- confidence: float 0-1\n"
            f"- attention_weights: dict mapping context features to attention weights\n"
            f"- counterfactual: string describing minimal change to flip exposure\n\n"
            f"JSON response:"
        )

    def _parse_output(self, text: str) -> dict:
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

        result = {}
        for field in ["exposure_score", "regression_risk", "confidence"]:
            m = re.search(rf'"{field}"\s*:\s*([0-9.]+)', text)
            if m:
                result[field] = float(m.group(1))

        return result

    def assess(self, vuln: VulnerabilityRecord, asset: AssetRecord) -> AgentOutput:
        import torch

        zone_idx = _zone_index(asset.network_zone)
        crit_bucket = _criticality_bucket(asset.business_criticality)
        arm_id = zone_idx * 3 + crit_bucket

        self.policy.select_arm({"zone": zone_idx, "criticality_bucket": crit_bucket})

        prompt = self._build_prompt(vuln, asset)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = self._parse_output(generated)

        zone_factor = {0: 0.9, 1: 0.6, 2: 0.3}.get(zone_idx, 0.5)
        exposure_score = float(parsed.get("exposure_score", zone_factor * asset.business_criticality))
        regression_risk = float(parsed.get("regression_risk", 0.2))
        confidence = float(parsed.get("confidence", 0.7))
        counterfactual = parsed.get("counterfactual", "Move asset to internal zone to reduce exposure.")

        inputs_dict = {
            "network_zone": zone_idx,
            "business_criticality": asset.business_criticality,
            "software_overlap": len(asset.installed_software),
            "deployed_controls": len(asset.deployed_controls),
        }
        attention_weights = self.compute_attention_weights(inputs_dict)

        return AgentOutput(
            risk_score=exposure_score,
            confidence=confidence,
            techniques=[],
            shap_values={**attention_weights, "regression_risk": regression_risk},
            explanation=counterfactual,
        )

    def compute_attention_weights(self, inputs: dict) -> dict:
        zone = inputs.get("network_zone", 2)
        criticality = inputs.get("business_criticality", 0.5)
        software_count = inputs.get("software_overlap", 0)
        controls_count = inputs.get("deployed_controls", 0)

        raw = {
            "network_zone": (2 - zone) / 2.0,
            "business_criticality": float(criticality),
            "software_overlap": min(software_count / 20.0, 1.0),
            "deployed_controls": max(0.0, 1.0 - controls_count / 10.0),
        }
        total = sum(raw.values()) + 1e-9
        return {k: v / total for k, v in raw.items()}

    def update_policy(self, arm_id: int, reward: float):
        self.policy.update(arm_id, reward)

    def get_output_vector(self, output: AgentOutput) -> np.ndarray:
        regression_risk = output.shap_values.get("regression_risk", 0.0)
        attention = [
            output.shap_values.get("network_zone", 0.0),
            output.shap_values.get("business_criticality", 0.0),
            output.shap_values.get("software_overlap", 0.0),
            output.shap_values.get("deployed_controls", 0.0),
        ]
        return np.array([output.risk_score, output.confidence, regression_risk] + attention, dtype=np.float32)
