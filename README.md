# Hierarchical Agentic AI Pipeline for Cybersecurity Risk Assessment

## Citation

```
A Hierarchical Agentic AI Pipeline for Cybersecurity Risk Assessment with Runtime Integrity Verification
```

This repository implements a complete hierarchical multi-agent system for automated cybersecurity risk assessment. The pipeline combines two parallel task-tier agents (vulnerability analysis and contextual awareness) with a supervisor-tier agent that performs integrity verification, confidence-weighted risk synthesis, and exact NIST SP 800-53 control recommendation via submodular set-coverage over a structured knowledge graph.

## Architecture

```
                    ┌─────────────────────────────────────┐
                    │         HierarchicalPipeline         │
                    └──────────────┬──────────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                    │
    ┌─────────▼──────────┐         │         ┌──────────▼─────────┐
    │  VulnerabilityAgent │         │         │ContextualAwareness │
    │  Llama-3.1-8B-Inst  │         │         │ Llama-3.1-8B-Inst  │
    │  Thompson Sampling  │         │         │  Discounted UCB    │
    └─────────┬──────────┘         │         └──────────┬─────────┘
              │                    │                    │
              │           ┌────────▼────────┐           │
              └──────────►│ SupervisorAgent │◄──────────┘
                          │  Mistral-7B     │
                          │  SW-UCB         │
                          │  IsolationForest│
                          └────────┬────────┘
                                   │
                    ┌──────────────┼──────────────┐
                    │              │              │
           ┌────────▼────┐  ┌──────▼──────┐ ┌───▼────────────┐
           │  Knowledge  │  │    FAIR     │ │  PipelineResult │
           │   Graph     │  │   Reward   │ │  + Explanations │
           │CWE→ATT&CK   │  └─────────────┘ └────────────────┘
           │→D3FEND→NIST │
           └─────────────┘
```

## Installation

```bash
git clone <repository-url>
cd ragagent-dummy
pip install -r requirements.txt
```

## Data Preparation

### NVD CVE Data
Download from the NVD API v2: `https://services.nvd.nist.gov/rest/json/cves/2.0`

### EPSS Scores
Download from FIRST: `https://epss.cyentia.com/epss_scores-YYYY-MM-DD.csv.gz`

### CISA KEV Catalog
Download from CISA: `https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json`

### ATT&CK Data
Download MITRE ATT&CK STIX bundle: `https://github.com/mitre/cti`

## Knowledge Graph Construction

```bash
python scripts/build_knowledge_graph.py
```

This validates the graph and prints statistics including node counts, edge counts, and sample CWE→NIST traversal paths.

## Running the Pipeline on a Single CVE-Asset Pair

```python
from src.knowledge_graph import SecurityKnowledgeGraph
from src.vulnerability_agent import VulnerabilityAgent
from src.contextual_awareness_agent import ContextualAwarenessAgent
from src.supervisor_agent import SupervisorAgent
from src.fairguard import FAIRReward
from src.pipeline import HierarchicalPipeline
from src.data_types import VulnerabilityRecord, ThreatIntelligence, AssetRecord

kg = SecurityKnowledgeGraph.build_graph_from_data("data/kg")

va = VulnerabilityAgent(model_name="meta-llama/Llama-3.1-8B-Instruct", device="cuda")
ca = ContextualAwarenessAgent(model_name="meta-llama/Llama-3.1-8B-Instruct", device="cuda")
supervisor = SupervisorAgent(model_name="mistralai/Mistral-7B-Instruct-v0.2", device="cuda", kg=kg)
fair = FAIRReward()

pipeline = HierarchicalPipeline(va, ca, supervisor, kg, fair, device="cuda")

vuln = VulnerabilityRecord(
    cve_id="CVE-2021-44228",
    cwe_ids=["CWE-502"],
    cvss_score=10.0,
    description="Apache Log4j2 JNDI injection remote code execution vulnerability",
    published_date="2021-12-10T00:00:00.000",
)

intel = ThreatIntelligence(
    epss_score=0.975,
    poc_available=True,
    attack_techniques=["T1190", "T1059.001"],
    in_kev=True,
)

asset = AssetRecord(
    asset_id="web-server-01",
    network_zone="internet-facing",
    business_criticality=0.85,
    installed_software=["log4j/2.14.0", "java/11.0.0", "tomcat/9.0.0"],
    deployed_controls={"SC-7", "AU-2"},
    patch_history=["2021-10-01", "2021-11-15"],
)

result = pipeline.run(vuln, asset, intel, baseline=set())

print(f"Action: {result.action.mitigation}")
print(f"Joint Risk: {result.action.joint_risk:.3f}")
print(f"Recommended Controls: {result.action.controls}")
print(f"Technical: {result.tech_explanation}")
print(f"Lay: {result.lay_explanation}")
```

## Running All Experiments

```bash
python scripts/run_all_experiments.py
```

Or run individually:

```bash
python experiments/exp_7_1_risk_accuracy.py      # RQ1: Risk Assessment Accuracy
python experiments/exp_7_2_control_recommendation.py  # RQ2: Control Recommendation
python experiments/exp_7_3_integrity_verification.py  # RQ3: Integrity Verification
python experiments/exp_7_4_adaptation.py         # RQ4: Non-stationarity Adaptation
python experiments/exp_7_5_fair_calibration.py   # RQ5: FAIR Calibration
python experiments/exp_7_6_explanation_quality.py # RQ6: Explanation Quality
python experiments/exp_7_7_scalability.py        # RQ7: Scalability
python experiments/ablation_study.py             # Ablation Study
python experiments/cross_org_generalization.py   # Cross-Organization Generalization
```

## File Structure

```
ragagent-dummy/
├── src/
│   ├── data_types.py              # Core dataclasses
│   ├── bandit_policies.py         # Thompson Sampling, Discounted UCB, SW-UCB
│   ├── knowledge_graph.py         # SecurityKnowledgeGraph + greedy set cover
│   ├── vulnerability_agent.py     # VulnerabilityAgent (Llama-3.1-8B + Thompson)
│   ├── contextual_awareness_agent.py  # ContextualAwarenessAgent (Llama + D-UCB)
│   ├── supervisor_agent.py        # SupervisorAgent (Mistral-7B + SW-UCB + IForest)
│   ├── fairguard.py               # FAIR reward + credit assignment
│   ├── pipeline.py                # HierarchicalPipeline orchestration
│   ├── data_loader.py             # NVD/EPSS/KEV data loading
│   ├── baselines.py               # CVSS-Only, XGBoost, Single-Agent, Flat baselines
│   └── metrics.py                 # Evaluation metrics
├── experiments/
│   ├── exp_7_1_risk_accuracy.py
│   ├── exp_7_2_control_recommendation.py
│   ├── exp_7_3_integrity_verification.py
│   ├── exp_7_4_adaptation.py
│   ├── exp_7_5_fair_calibration.py
│   ├── exp_7_6_explanation_quality.py
│   ├── exp_7_7_scalability.py
│   ├── ablation_study.py
│   └── cross_org_generalization.py
├── data/
│   ├── kg/
│   │   ├── cwe_nodes.json
│   │   ├── attack_nodes.json
│   │   ├── d3fend_nodes.json
│   │   ├── nist_nodes.json
│   │   └── edges.json
│   ├── sample_cves.json
│   ├── sample_assets.json
│   ├── epss_sample.csv
│   ├── kev_sample.csv
│   └── cisa_advisory_controls.json
├── scripts/
│   ├── build_knowledge_graph.py
│   └── run_all_experiments.py
├── results/
│   └── figures/
└── requirements.txt
```

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| LoRA rank r | 16 | Low-rank adaptation dimension |
| LoRA alpha | 32 | LoRA scaling factor |
| Learning rate | 3e-4 | AdamW learning rate |
| Batch size | 16 | Training batch size |
| Epochs | 10 | Fine-tuning epochs |
| γ (gamma) | 0.85 | Discounted UCB discount factor |
| τ (tau) | 80 | SW-UCB sliding window size |
| λ (lambda) | 0.4 | Regression risk weight |
| δ (delta) | 0.65 | Integrity check threshold |
| κ (kappa) | 0.1 | FAIR implementation cost weight |
| β_p | 0.2 | FAIR disruption penalty |

## Results Summary (Table 4)

| Method | Precision | Recall | F1 | AUC-ROC |
|--------|-----------|--------|----|---------|
| CVSS-Only | 0.712±0.018 | 0.681±0.022 | 0.696±0.019 | 0.743±0.016 |
| EPSS-Only | 0.731±0.015 | 0.718±0.019 | 0.724±0.017 | 0.768±0.014 |
| XGBoost | 0.798±0.021 | 0.783±0.024 | 0.790±0.022 | 0.841±0.018 |
| Single-Agent LLM | 0.812±0.019 | 0.801±0.021 | 0.806±0.020 | 0.858±0.016 |
| Flat Multi-Agent | 0.824±0.017 | 0.819±0.020 | 0.821±0.018 | 0.871±0.015 |
| **Proposed Pipeline** | **0.863±0.014** | **0.851±0.017** | **0.857±0.015** | **0.912±0.012** |
