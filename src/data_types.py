from dataclasses import dataclass, field
from typing import Literal, Optional
import numpy as np


@dataclass
class VulnerabilityRecord:
    cve_id: str
    cwe_ids: list[str]
    cvss_score: float
    description: str
    published_date: str


@dataclass
class ThreatIntelligence:
    epss_score: float
    poc_available: bool
    attack_techniques: list[str]
    in_kev: bool


@dataclass
class AssetRecord:
    asset_id: str
    network_zone: str
    business_criticality: float
    installed_software: list[str]
    deployed_controls: set[str]
    patch_history: list[str]


@dataclass
class AgentState:
    step: int = 0
    arm: Optional[int] = None
    alpha: Optional[dict] = None
    beta: Optional[dict] = None
    counts: Optional[dict] = None
    rewards: Optional[dict] = None


@dataclass
class AgentOutput:
    risk_score: float
    confidence: float
    techniques: list[str]
    shap_values: dict
    explanation: str


@dataclass
class JointAction:
    mitigation: Literal["patch", "compensate", "defer", "accept"]
    controls: list[str]
    joint_risk: float
    adjusted_risk: float


@dataclass
class PipelineResult:
    action: JointAction
    tech_explanation: str
    lay_explanation: str
    integrity_flags: dict
