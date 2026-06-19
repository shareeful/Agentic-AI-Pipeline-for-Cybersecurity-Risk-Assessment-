import json
import csv
import os
import numpy as np
from datetime import datetime
from src.data_types import VulnerabilityRecord, AssetRecord, ThreatIntelligence


def load_nvd_cves(data_path: str, start_date: str, end_date: str) -> list:
    with open(data_path) as f:
        data = json.load(f)

    start_dt = datetime.fromisoformat(start_date)
    end_dt = datetime.fromisoformat(end_date)

    records = []

    vulnerabilities = data.get("vulnerabilities", data) if isinstance(data, dict) else data

    for item in vulnerabilities:
        cve = item.get("cve", item)

        cve_id = cve.get("id", "")
        published = cve.get("published", "")

        if published:
            try:
                pub_dt = datetime.fromisoformat(published.replace("Z", "+00:00").split("+")[0])
                if not (start_dt <= pub_dt <= end_dt):
                    continue
            except (ValueError, TypeError):
                pass

        desc_list = cve.get("descriptions", [])
        description = next((d["value"] for d in desc_list if d.get("lang") == "en"), "")

        metrics = cve.get("metrics", {})
        cvss_score = 0.0
        for key in ["cvssMetricV31", "cvssMetricV30", "cvssMetricV2"]:
            metrics_list = metrics.get(key, [])
            if metrics_list:
                cvss_data = metrics_list[0].get("cvssData", {})
                cvss_score = float(cvss_data.get("baseScore", 0.0))
                break

        weaknesses = cve.get("weaknesses", [])
        cwe_ids = []
        for w in weaknesses:
            for desc in w.get("description", []):
                val = desc.get("value", "")
                if val.startswith("CWE-"):
                    cwe_ids.append(val)

        if not cwe_ids:
            cwe_ids = ["CWE-20"]

        records.append(VulnerabilityRecord(
            cve_id=cve_id,
            cwe_ids=cwe_ids,
            cvss_score=cvss_score,
            description=description[:500],
            published_date=published,
        ))

    return records


def load_epss_scores(epss_path: str) -> dict:
    scores = {}
    with open(epss_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cve_id = row.get("cve_id", "").strip()
            epss = row.get("epss", "0").strip()
            try:
                scores[cve_id] = float(epss)
            except ValueError:
                scores[cve_id] = 0.0
    return scores


def load_kev_catalog(kev_path: str) -> set:
    kev_ids = set()
    with open(kev_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cve_id = row.get("cveID", "").strip()
            if cve_id:
                kev_ids.add(cve_id)
    return kev_ids


def load_attack_mappings(mappings_path: str) -> dict:
    with open(mappings_path) as f:
        return json.load(f)


def load_asset_profiles(profiles_path: str) -> list:
    with open(profiles_path) as f:
        data = json.load(f)

    assets = []
    for item in data:
        assets.append(AssetRecord(
            asset_id=item["asset_id"],
            network_zone=item["network_zone"],
            business_criticality=float(item["business_criticality"]),
            installed_software=item.get("installed_software", []),
            deployed_controls=set(item.get("deployed_controls", [])),
            patch_history=item.get("patch_history", []),
        ))

    return assets


def create_temporal_split(records: list, train_end: str, test_start: str) -> tuple:
    train_end_dt = datetime.fromisoformat(train_end)
    test_start_dt = datetime.fromisoformat(test_start)

    train = []
    test = []

    for r in records:
        if not r.published_date:
            train.append(r)
            continue
        try:
            pub_dt = datetime.fromisoformat(r.published_date.replace("Z", "+00:00").split("+")[0])
            if pub_dt <= train_end_dt:
                train.append(r)
            elif pub_dt >= test_start_dt:
                test.append(r)
        except (ValueError, TypeError):
            train.append(r)

    return train, test


def build_feature_vector(vuln: VulnerabilityRecord, intel: ThreatIntelligence, asset: AssetRecord) -> np.ndarray:
    zone_map = {"internet-facing": 2, "dmz": 1, "internal": 0}
    zone_encoded = float(zone_map.get(asset.network_zone.lower(), 0))

    cwe_categories = {"injection": 0, "memory": 1, "auth": 2, "other": 3}
    cwe_category = 3
    injection_cwes = {"CWE-79", "CWE-89", "CWE-78", "CWE-94"}
    memory_cwes = {"CWE-190", "CWE-125", "CWE-787", "CWE-416", "CWE-476"}
    auth_cwes = {"CWE-287", "CWE-306", "CWE-295", "CWE-285", "CWE-863"}
    for cwe in vuln.cwe_ids:
        if cwe in injection_cwes:
            cwe_category = 0
            break
        elif cwe in memory_cwes:
            cwe_category = 1
            break
        elif cwe in auth_cwes:
            cwe_category = 2
            break

    epss_quartile = min(3, int(intel.epss_score * 4))
    cvss_quartile = min(3, int((vuln.cvss_score / 10.0) * 4))

    if vuln.published_date:
        try:
            pub_dt = datetime.fromisoformat(vuln.published_date.replace("Z", "+00:00").split("+")[0])
            days_since = (datetime.now() - pub_dt).days
        except (ValueError, TypeError):
            days_since = 365
    else:
        days_since = 365

    software_overlap = float(len(asset.installed_software))
    control_baseline_size = float(len(asset.deployed_controls))

    disruption_rate = 0.1 if len(asset.patch_history) > 10 else 0.3

    features = np.array([
        vuln.cvss_score,
        intel.epss_score,
        float(intel.poc_available),
        float(intel.in_kev),
        float(len(intel.attack_techniques)),
        asset.business_criticality,
        zone_encoded,
        software_overlap,
        float(len(asset.patch_history)),
        disruption_rate,
        float(cwe_category),
        control_baseline_size,
        float(epss_quartile),
        float(cvss_quartile),
        float(min(days_since, 3650)) / 3650.0,
    ], dtype=np.float32)

    return features
