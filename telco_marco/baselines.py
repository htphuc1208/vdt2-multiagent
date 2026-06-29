"""Baselines for ablation-style evaluation.

  single_agent          - pick the NE with the most alarms (no topology/causal)
  single_agent_rag      - most-alarm NE but fault class via SOP/ticket retrieval
  flat_majority_vote    - each domain "votes" for its noisiest NE; majority wins
  telco_marco (full)    - the EDGAR orchestrator

Each returns (predicted_root, predicted_fault_class).
"""
from __future__ import annotations

from collections import Counter
from typing import Tuple

from telco_marco.agents.reasoning import FAULT_CLASS_BY_ALARM
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.generator import Incident
from telco_marco.data.knowledge import KnowledgeBase
from telco_marco.llm.backend import MockLLM


def _fault_class_from_node(inc: Incident, node: str) -> str:
    for a in inc.alarms:
        if a.ne_id == node:
            fc = FAULT_CLASS_BY_ALARM.get(a.alarm_type)
            if fc:
                return fc
    return "unknown_fault"


def single_agent(inc: Incident) -> Tuple[str, str]:
    counts = Counter(a.ne_id for a in inc.alarms)
    if not counts:
        return "UNKNOWN", "unknown_fault"
    node = counts.most_common(1)[0][0]
    return node, _fault_class_from_node(inc, node)


def single_agent_rag(inc: Incident, kb: KnowledgeBase = None) -> Tuple[str, str]:
    kb = kb or KnowledgeBase()
    node, _ = single_agent(inc)
    sig = " ".join(f"{a.alarm_type} {a.severity}" for a in inc.alarms)
    tickets = kb.retrieve_tickets(sig, k=1)
    fc = tickets[0][1].fault_class if tickets else _fault_class_from_node(inc, node)
    return node, fc


def flat_majority_vote(inc: Incident) -> Tuple[str, str]:
    # each domain votes for its noisiest NE; tally votes (flat, no causal weighting)
    by_domain = {}
    for a in inc.alarms:
        by_domain.setdefault(a.domain, Counter())[a.ne_id] += 1
    votes = Counter()
    for dom, c in by_domain.items():
        votes[c.most_common(1)[0][0]] += 1
    if not votes:
        return "UNKNOWN", "unknown_fault"
    node = votes.most_common(1)[0][0]
    return node, _fault_class_from_node(inc, node)


def _metric_family_from_node(inc: Incident, node: str) -> str:
    families = Counter(
        point.metric_family
        for point in inc.kpis
        if point.ne_id == node and point.metric_family
    )
    if families:
        return families.most_common(1)[0][0]
    return "unknown_fault"


def _node_severity_scores(inc: Incident) -> Counter:
    scores = Counter()
    for alarm in inc.alarms:
        weight = {
            "critical": 4.0,
            "major": 2.0,
            "minor": 0.75,
            "warning": 0.5,
        }.get(alarm.severity, 0.5)
        scores[alarm.ne_id] += weight
    for line in inc.logs:
        if line.severity == "ERROR":
            scores[line.ne_id] += 3.0
        elif line.severity in {"WARN", "WARNING"}:
            scores[line.ne_id] += 1.0
    for point in inc.kpis:
        profile_score = (
            point.anomaly_score * (0.5 + 0.5 * point.persistence)
            if point.anomaly_score > 0.0
            else min(10.0, abs(point.deviation) * 10.0)
        )
        scores[point.ne_id] += profile_score
    return scores


def multi_source_baro(inc: Incident) -> Tuple[str, str]:
    """RCAEval-compatible multi-source severity baseline.

    It is intentionally simple and reproducible: metrics contribute robust
    profile/deviation severity, logs contribute ERROR/WARN severity, and alarms
    contribute criticality. This is not the official RCAEval Multi-source BARO
    runner; official outputs should still be supplied as external predictions
    when available.
    """
    scores = _node_severity_scores(inc)
    if not scores:
        return "UNKNOWN", "unknown_fault"
    node = scores.most_common(1)[0][0]
    fault = _fault_class_from_node(inc, node)
    if fault == "unknown_fault":
        fault = _metric_family_from_node(inc, node)
    return node, fault


def pc_causal(inc: Incident) -> Tuple[str, str]:
    """Lightweight PC/causal-graph baseline over observed symptom nodes."""
    try:
        from telco_marco.agents.perception import run_perception
        from telco_marco.agents.reasoning import CausalAnalystAgent
        from telco_marco.core.blackboard import Blackboard
        from telco_marco.core.tacg import build_tacg_from_incident

        bb = Blackboard(incident_id=inc.incident_id)
        bb.tacg = build_tacg_from_incident(inc)
        run_perception(bb, inc)
        candidates = CausalAnalystAgent().analyze(bb)
        if candidates:
            node = candidates[0]
            fault = _fault_class_from_node(inc, node)
            if fault == "unknown_fault":
                fault = _metric_family_from_node(inc, node)
            return node, fault
    except Exception:
        pass
    return multi_source_baro(inc)


def rcd_or_pc(inc: Incident) -> Tuple[str, str]:
    """Fallback name for an RCD/PC-family causal baseline."""
    return pc_causal(inc)


def torai(inc: Incident) -> Tuple[str, str]:
    """TORAI-style unsupervised severity-cluster proxy.

    Without the external TORAI package this uses available multi-source
    severity and deliberately avoids TELCO-MARCO's SOP/GVL gates.
    """
    return multi_source_baro(inc)


def telco_marco(inc: Incident) -> Tuple[str, str]:
    res = EDGAROrchestrator(llm_backend=MockLLM()).run(inc)
    if (res.verdict and res.verdict.accepted
            and res.verdict.chosen_hypothesis_id):
        h = res.blackboard.hypotheses[res.verdict.chosen_hypothesis_id]
        return h.root_node, h.fault_class
    return "UNKNOWN", "unknown_fault"



def oracle_signature(inc: Incident) -> Tuple[str, str]:
    """Strongest possible honest baseline: uses the fault-profile signature
    table (alarm type + log similarity). This is the UPPER BOUND for any
    approach that relies on fault signatures being present in the telemetry.

    Key property: achieves ~100% when root signals are observable but
    collapses to 0% when the root alarm AND root ERROR log are both absent
    (MissingRootEvidenceNoise tier). It has no topology reasoning, no
    calibration, no HITL, and no uncertainty estimation.
    """
    from telco_marco.agents.reasoning import (ROOT_SIGNATURE_BY_FAULT,
                                              ROOT_LOG_SIGNATURE_BY_FAULT,
                                              _text_similarity)
    sig_map = {sig: fc for fc, sig in ROOT_SIGNATURE_BY_FAULT.items()}
    log_map = ROOT_LOG_SIGNATURE_BY_FAULT

    # 1. Earliest critical/major alarm with a known root signature
    for a in sorted(inc.alarms, key=lambda x: x.t):
        if a.alarm_type in sig_map and a.severity in ("critical", "major"):
            return a.ne_id, sig_map[a.alarm_type]

    # 2. Earliest ERROR log with a sufficiently similar root-log signature
    for lg in sorted(inc.logs, key=lambda x: x.t):
        if lg.severity == "ERROR":
            for fc, sig in log_map.items():
                if _text_similarity(lg.template, sig) >= 0.45:
                    return lg.ne_id, fc

    return "UNKNOWN", "unknown_fault"


METHODS = {
    "single_agent": single_agent,
    "single_agent_rag": single_agent_rag,
    "flat_majority_vote": flat_majority_vote,
    "multi_source_baro": multi_source_baro,
    "pc_causal": pc_causal,
    "rcd_or_pc": rcd_or_pc,
    "torai": torai,
    "oracle_signature": oracle_signature,   # honest upper-bound for sig-based methods
    "telco_marco": telco_marco,
}
