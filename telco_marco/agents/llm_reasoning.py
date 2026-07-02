"""LLM-first hypothesis generation (structured output).

This module gives the LLM the primary diagnostic role. It proposes/ranks
evidence-grounded root-cause hypotheses using
structured JSON output. Crucially:

  * Every proposed root must reference existing evidence on the blackboard.
  * Every proposal still passes through the Verifier (GVL) before EWAC scoring.
  * The LLM cannot invent facts; it can only connect existing evidence,
    topology and observation-profile artifacts.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import (Argument, EvidenceKind, Hypothesis,
                                      InformationRequest, LLMArbitrationAdvice,
                                      LLMArbitrationRank,
                                      LLMCounterfactualAudit,
                                      LLMCounterfactualCheck,
                                      LLMSelfConsistencyBranch,
                                      LLMSelfConsistencyVote)
from telco_marco.llm.backend import (LLMBackend, LLMConfigurationError,
                                     LLMRequestError)


SYSTEM_PROMPT = """\
You are the PRIMARY telecom NOC root-cause analyst in a multi-agent incident
system. Given evidence, topology and optional time-aligned observation profiles,
rank up to 5 root-cause hypotheses. Each hypothesis MUST:
  1. Name a specific NE (node) that exists in the topology.
  2. Cite at least 2 evidence IDs from the provided list.
  3. State a falsification test (how to disprove it).
  4. Separate root cause from downstream symptoms.
  5. Infer fault_class from supplied evidence/profile text; do not copy a tool
     fault hint unless the cited evidence supports it.

Respond ONLY with a JSON object:
{"hypotheses": [
  {"root_node": "...", "fault_class": "...", "evidence_refs": ["ev-...", ...],
   "confidence": 0.0, "reasoning": "...", "falsification_test": "..."}
]}

If no evidence-grounded hypothesis is possible, return {"hypotheses": []}.
Do NOT invent evidence IDs that are not in the provided list.
"""


CRITIC_SYSTEM_PROMPT = """\
You are the ADVERSARIAL CRITIC in a telecom multi-agent RCA system.
Given candidate hypotheses, evidence, topology and verifier state, produce a
grounded critique for each hypothesis. You MUST cite only evidence IDs supplied
in the input and only hypothesis IDs supplied in the input.

Return ONLY a JSON object:
{"critiques": [
  {
    "hypothesis_id": "hyp-...",
    "support": "one concise support argument",
    "objections": ["concise objection"],
    "missing_evidence": ["specific observation needed"],
    "evidence_refs": ["ev-..."],
    "confidence_adjustment": -0.1
  }
]}

Rules:
- Do not decide the final verdict.
- Do not invent nodes, evidence, commands, vendors, or telemetry.
- Prefer falsification-oriented objections over generic doubt.
- If a hypothesis is already well verified, say why the objection list is empty.
"""


REQUEST_SYSTEM_PROMPT = """\
You are the ACTIVE EVIDENCE PLANNER in a telecom NOC multi-agent RCA system.
The current verdict is inconclusive or blocked by uncertainty. Choose the next
telemetry requests that would most reduce uncertainty.

Return ONLY a JSON object:
{"requests": [
  {
    "node_ref": "NE-ID",
    "evidence_kinds": ["alarm", "log", "kpi"],
    "rationale": "why this telemetry is needed",
    "expected_information_gain": 0.0,
    "priority": 1,
    "hypothesis_id": "hyp-..."
  }
]}

Rules:
- Use only nodes and hypothesis IDs supplied in the input.
- evidence_kinds may contain only: alarm, log, kpi, topology.
- Prefer direct root-signal checks and upstream-dependency checks.
- Do not propose network changes; propose observations only.
"""


ARBITRATION_SYSTEM_PROMPT = """\
You are the LLM ARBITRATION ADVISOR in a telecom multi-agent RCA system.
Given verified hypotheses, grounded critiques, evidence and topology signals,
rank the hypotheses for the EWAC Judge. You are an advisor only: do not claim
final authority and do not propose network changes.

Return ONLY a JSON object:
{"rankings": [
  {
    "hypothesis_id": "hyp-...",
    "rank": 1,
    "confidence": 0.0,
    "rationale": "short reason grounded in supplied evidence",
    "evidence_refs": ["ev-..."],
    "risk_notes": ["why this may still be unsafe/uncertain"]
  }
]}

Rules:
- Use only supplied hypothesis IDs and evidence IDs.
- Prefer hypotheses that are verified, low-uncertainty, temporally prior, and
  explain downstream symptoms without being overly broad.
- Penalize downstream symptoms masquerading as roots.
- If all hypotheses are weak, rank them but include risk_notes.
"""


COUNTERFACTUAL_SYSTEM_PROMPT = """\
You are the LLM COUNTERFACTUAL STRESS TESTER in a telecom NOC RCA system.
The Judge may have an accepted or leading verdict. Your job is to search for
ways that verdict could be wrong before operator handoff.

Return ONLY a JSON object:
{"summary": "short audit summary", "overall_risk": 0.0, "checks": [
  {
    "hypothesis_id": "hyp-...",
    "status": "passed",
    "claim": "counterfactual or contradiction being tested",
    "rationale": "why this strengthens/weakens the verdict",
    "evidence_refs": ["ev-..."],
    "uncertainty_delta": 0.0,
    "information_requests": [
      {
        "node_ref": "NE-ID",
        "evidence_kinds": ["alarm", "log", "kpi"],
        "rationale": "observation needed to resolve this counterfactual",
        "expected_information_gain": 0.0,
        "priority": 1
      }
    ]
  }
]}

Rules:
- Use only supplied hypothesis IDs, evidence IDs and topology node IDs.
- status must be one of: passed, warning, contradicted, needs_evidence.
- You may only tighten safety: identify contradictions, missing telemetry or
  residual risk. Do NOT lower uncertainty, raise confidence, accept a verdict,
  propose network changes, or invent observations.
- Prefer concrete falsification checks over generic caveats.
"""


def _build_context(bb: Blackboard) -> str:
    """Serialize blackboard state into a compact context for the LLM."""
    topo_nodes = list(bb.tacg.topology.elements.keys()) if bb.tacg else []
    topology_edges = []
    if bb.tacg:
        for parent, children in bb.tacg.topology.children.items():
            for child in children:
                topology_edges.append({"parent": parent, "child": child})
    evidence_items = []
    for ev in bb.evidence.values():
        evidence_items.append({
            "id": ev.id,
            "kind": ev.kind.value,
            "node": ev.node_ref,
            "summary": ev.summary[:100],
            "severity": ev.payload.get("severity", ""),
            "t": ev.payload.get("t"),
        })
    observation_profile = []
    if bb.observation_profile:
        observation_profile = [
            {
                "node": node.node_ref,
                "fused_score": node.fused_score,
                "role_hint": node.role_hint,
                "first_seen": node.first_seen,
                "last_seen": node.last_seen,
                "modalities": node.modality_counts,
                "metric_family": node.dominant_metric_family,
                "downstream_support": node.downstream_support,
                "evidence_refs": node.evidence_refs[:8],
            }
            for node in bb.observation_profile.nodes[:12]
        ]
    diagnostic_tools = []
    if bb.diagnostic_tool_audit:
        diagnostic_tools = [
            {
                "node_ref": candidate.node_ref,
                "root_score": candidate.root_score,
                "fault_class": candidate.fault_class,
                "fault_score": candidate.fault_score,
                "sop_ref": candidate.sop_ref,
                "sop_score": candidate.sop_score,
                "causal_coverage": candidate.causal_coverage,
                "specificity": candidate.specificity,
                "counterfactual_support": candidate.counterfactual_support,
                "evidence_refs": candidate.evidence_refs[:8],
                "rationale": candidate.rationale[:260],
            }
            for candidate in bb.diagnostic_tool_audit.candidates[:8]
        ]
    existing = [{"root_node": h.root_node, "fault_class": h.fault_class}
                for h in bb.hypotheses.values()]
    ctx = {
        "topology_nodes": topo_nodes,
        "topology_edges": topology_edges[:80],
        "evidence": evidence_items[:30],  # cap for context window
        "time_aligned_observation_profile": observation_profile,
        "diagnostic_tool_audit": diagnostic_tools,
        "existing_hypotheses": existing,
        "symptom_nodes": list(bb.tacg.symptom_nodes()) if bb.tacg else [],
    }
    return json.dumps(ctx, indent=1)


def _parse_response(raw: str, bb: Blackboard) -> List[Dict[str, Any]]:
    """Parse and validate the LLM's structured response."""
    try:
        # Extract JSON array from response (handle markdown fencing)
        text = raw.strip()
        if text.startswith("```"):
            text = "\n".join(text.split("\n")[1:])
            if text.endswith("```"):
                text = text[:-3]
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            proposals = parsed.get("hypotheses", [])
        else:
            proposals = parsed
        if not isinstance(proposals, list):
            return []
    except (json.JSONDecodeError, ValueError):
        return []

    valid_nodes = set(bb.tacg.topology.elements.keys()) if bb.tacg else set()
    valid_ev_ids = set(bb.evidence.keys())
    validated = []

    for p in proposals:
        if not isinstance(p, dict):
            continue
        root = p.get("root_node", "")
        refs = p.get("evidence_refs", [])
        fc = p.get("fault_class", "unknown_fault")
        # Validation: root must exist, evidence refs must be real
        if root not in valid_nodes:
            continue
        valid_refs = [r for r in refs if r in valid_ev_ids]
        if len(valid_refs) < 2:
            continue  # reject under-evidenced proposals
        # Don't duplicate existing hypotheses
        if any(h.root_node == root for h in bb.hypotheses.values()):
            continue
        validated.append({
            "root_node": root,
            "fault_class": fc,
            "evidence_refs": valid_refs,
            "confidence": p.get("confidence", 0.0),
            "reasoning": p.get("reasoning", ""),
            "falsification_test": p.get("falsification_test", ""),
        })

    return validated[:5]  # cap at 5 suggestions


def _json_object(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        obj = json.loads(text[start:end + 1])
        return obj if isinstance(obj, dict) else {}
    except (json.JSONDecodeError, ValueError):
        return {}


def _critic_context(bb: Blackboard, top_k: int = 5) -> str:
    hypotheses = []
    for h in bb.ranked_hypotheses()[:top_k]:
        evidence = [
            {
                "id": ev.id,
                "kind": ev.kind.value,
                "node": ev.node_ref,
                "summary": ev.summary[:160],
                "strength": ev.strength,
                "t": ev.payload.get("t"),
                "severity": ev.payload.get("severity", ""),
            }
            for ev in bb.evidence_for(h.evidence_refs)[:12]
        ]
        hypotheses.append({
            "id": h.id,
            "root_node": h.root_node,
            "fault_class": h.fault_class,
            "statement": h.statement,
            "verified": h.verified,
            "uncertainty": h.uncertainty,
            "existing_rebuttals": h.rebuttals,
            "missing_evidence": h.missing_evidence,
            "verification_details": h.verification_details,
            "evidence": evidence,
            "causal_coverage": (
                round(bb.tacg.coverage(h.root_node), 4)
                if bb.tacg else 0.0
            ),
            "downstream_nodes": (
                bb.tacg.topology.downstream(h.root_node)[:12]
                if bb.tacg else []
            ),
        })
    topology_nodes = list(bb.tacg.topology.elements) if bb.tacg else []
    return json.dumps(
        {
            "incident_id": bb.incident_id,
            "topology_nodes": topology_nodes,
            "symptom_nodes": list(bb.tacg.symptom_nodes()) if bb.tacg else [],
            "hypotheses": hypotheses,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _parse_critiques(raw: str, bb: Blackboard) -> List[Dict[str, Any]]:
    obj = _json_object(raw)
    critiques = obj.get("critiques", [])
    if not isinstance(critiques, list):
        return []
    valid_hypotheses = set(bb.hypotheses)
    valid_evidence = set(bb.evidence)
    out = []
    for item in critiques:
        if not isinstance(item, dict):
            continue
        hyp_id = str(item.get("hypothesis_id", "")).strip()
        if hyp_id not in valid_hypotheses:
            continue
        refs = [
            ref for ref in item.get("evidence_refs", [])
            if isinstance(ref, str) and ref in valid_evidence
        ]

        def _clean_list(value, limit=5):
            if not isinstance(value, list):
                return []
            cleaned = []
            for entry in value:
                text = str(entry).strip()
                if text and text not in cleaned:
                    cleaned.append(text[:240])
                if len(cleaned) >= limit:
                    break
            return cleaned

        try:
            adjustment = max(
                -0.25,
                min(0.25, float(item.get("confidence_adjustment", 0.0))),
            )
        except (TypeError, ValueError):
            adjustment = 0.0
        out.append({
            "hypothesis_id": hyp_id,
            "support": str(item.get("support", "")).strip()[:500],
            "objections": _clean_list(item.get("objections")),
            "missing_evidence": _clean_list(item.get("missing_evidence")),
            "evidence_refs": refs,
            "confidence_adjustment": adjustment,
        })
    return out[:5]


def _request_context(bb: Blackboard, top_k: int = 5) -> str:
    hypotheses = []
    for h in bb.ranked_hypotheses()[:top_k]:
        hypotheses.append({
            "id": h.id,
            "root_node": h.root_node,
            "fault_class": h.fault_class,
            "confidence": h.confidence,
            "verified": h.verified,
            "uncertainty": h.uncertainty,
            "rebuttals": h.rebuttals,
            "missing_evidence": h.missing_evidence,
            "evidence_refs": h.evidence_refs[:10],
            "upstream_nodes": (
                bb.tacg.topology.upstream(h.root_node)[:8]
                if bb.tacg else []
            ),
        })
    observations = [
        {
            "id": ev.id,
            "kind": ev.kind.value,
            "node": ev.node_ref,
            "summary": ev.summary[:160],
            "t": ev.payload.get("t"),
            "severity": ev.payload.get("severity", ""),
        }
        for ev in list(bb.evidence.values())[:40]
    ]
    return json.dumps(
        {
            "incident_id": bb.incident_id,
            "valid_nodes": list(bb.tacg.topology.elements) if bb.tacg else [],
            "symptom_nodes": list(bb.tacg.symptom_nodes()) if bb.tacg else [],
            "hypotheses": hypotheses,
            "observations": observations,
            "existing_requests": [
                {
                    "node_ref": request.node_ref,
                    "evidence_kinds": [kind.value for kind in request.evidence_kinds],
                    "priority": request.priority,
                    "expected_information_gain": request.expected_information_gain,
                    "rationale": request.rationale,
                }
                for request in bb.information_requests[:12]
            ],
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _parse_requests(raw: str, bb: Blackboard) -> List[InformationRequest]:
    obj = _json_object(raw)
    rows = obj.get("requests", [])
    if not isinstance(rows, list):
        return []
    valid_nodes = set(bb.tacg.topology.elements) if bb.tacg else set()
    valid_hypotheses = set(bb.hypotheses)
    kind_by_value = {kind.value: kind for kind in EvidenceKind}
    allowed = {
        EvidenceKind.ALARM,
        EvidenceKind.LOG,
        EvidenceKind.KPI,
        EvidenceKind.TOPOLOGY,
    }
    parsed: List[InformationRequest] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        node_ref = str(row.get("node_ref", "")).strip()
        if node_ref not in valid_nodes:
            continue
        kinds = []
        for value in row.get("evidence_kinds", []):
            kind = kind_by_value.get(str(value).strip().lower())
            if kind in allowed and kind not in kinds:
                kinds.append(kind)
        if not kinds:
            kinds = [EvidenceKind.ALARM, EvidenceKind.LOG]
        try:
            ig = max(
                0.0,
                min(1.0, float(row.get("expected_information_gain", 0.0))),
            )
        except (TypeError, ValueError):
            ig = 0.0
        try:
            priority = max(1, min(9, int(row.get("priority", 3))))
        except (TypeError, ValueError):
            priority = 3
        hyp_id = row.get("hypothesis_id")
        if hyp_id not in valid_hypotheses:
            hyp_id = None
        rationale = str(row.get("rationale", "")).strip()[:400]
        if not rationale:
            rationale = "LLM evidence planner requested this telemetry to reduce uncertainty."
        parsed.append(
            InformationRequest(
                node_ref=node_ref,
                evidence_kinds=kinds,
                rationale=rationale,
                expected_information_gain=ig,
                priority=priority,
                hypothesis_id=hyp_id,
            )
        )
        if len(parsed) >= 12:
            break
    return parsed


def _arbitration_context(bb: Blackboard, top_k: int = 5) -> str:
    hypotheses = []
    for h in bb.ranked_hypotheses()[:top_k]:
        evidence = [
            {
                "id": ev.id,
                "kind": ev.kind.value,
                "node": ev.node_ref,
                "summary": ev.summary[:160],
                "strength": ev.strength,
                "t": ev.payload.get("t"),
                "severity": ev.payload.get("severity", ""),
            }
            for ev in bb.evidence_for(h.evidence_refs)[:12]
        ]
        critiques = [
            {
                "stance": arg.stance,
                "text": arg.text[:300],
                "evidence_refs": arg.evidence_refs[:8],
            }
            for arg in bb.arguments
            if arg.hypothesis_id == h.id
        ]
        hypotheses.append({
            "id": h.id,
            "root_node": h.root_node,
            "fault_class": h.fault_class,
            "source_agent": h.source_agent,
            "confidence": h.confidence,
            "verified": h.verified,
            "uncertainty": h.uncertainty,
            "verification_details": h.verification_details,
            "rebuttals": h.rebuttals,
            "missing_evidence": h.missing_evidence,
            "causal_coverage": (
                round(bb.tacg.coverage(h.root_node), 4)
                if bb.tacg else 0.0
            ),
            "specificity": (
                round(bb.tacg.specificity(h.root_node), 4)
                if bb.tacg else 0.0
            ),
            "evidence": evidence,
            "arguments": critiques[:12],
        })
    return json.dumps(
        {
            "incident_id": bb.incident_id,
            "symptom_nodes": list(bb.tacg.symptom_nodes()) if bb.tacg else [],
            "topology_nodes": list(bb.tacg.topology.elements) if bb.tacg else [],
            "hypotheses": hypotheses,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _parse_arbitration_advice(raw: str, bb: Blackboard) -> Optional[LLMArbitrationAdvice]:
    obj = _json_object(raw)
    rows = obj.get("rankings", [])
    if not isinstance(rows, list):
        return None
    valid_hypotheses = set(bb.hypotheses)
    valid_evidence = set(bb.evidence)
    seen = set()
    rankings: List[LLMArbitrationRank] = []

    def _risk_notes(value):
        if not isinstance(value, list):
            return []
        notes = []
        for item in value:
            text = str(item).strip()
            if text and text not in notes:
                notes.append(text[:240])
            if len(notes) >= 5:
                break
        return notes

    for row in rows:
        if not isinstance(row, dict):
            continue
        hyp_id = str(row.get("hypothesis_id", "")).strip()
        if hyp_id not in valid_hypotheses or hyp_id in seen:
            continue
        seen.add(hyp_id)
        try:
            rank = max(1, min(20, int(row.get("rank", len(rankings) + 1))))
        except (TypeError, ValueError):
            rank = len(rankings) + 1
        try:
            confidence = max(0.0, min(1.0, float(row.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        refs = [
            ref for ref in row.get("evidence_refs", [])
            if isinstance(ref, str) and ref in valid_evidence
        ]
        if not refs:
            refs = [
                ref for ref in bb.hypotheses[hyp_id].evidence_refs
                if ref in valid_evidence
            ][:4]
        rationale = str(row.get("rationale", "")).strip()[:500]
        if not rationale:
            rationale = "LLM arbitration advice accepted after ID validation."
        rankings.append(
            LLMArbitrationRank(
                hypothesis_id=hyp_id,
                rank=rank,
                confidence=confidence,
                rationale=rationale,
                evidence_refs=refs[:8],
                risk_notes=_risk_notes(row.get("risk_notes")),
            )
        )
        if len(rankings) >= 8:
            break
    if not rankings:
        return None
    rankings.sort(key=lambda item: (item.rank, -item.confidence))
    # Normalize duplicate/gappy ranks into a stable 1..N order after sorting.
    for idx, item in enumerate(rankings, 1):
        item.rank = idx
    return LLMArbitrationAdvice(rankings=rankings)


def _counterfactual_context(bb: Blackboard, top_k: int = 5) -> str:
    verdict = None
    if bb.verdict:
        verdict = {
            "id": bb.verdict.id,
            "chosen_hypothesis_id": bb.verdict.chosen_hypothesis_id,
            "accepted": bb.verdict.accepted,
            "confidence": bb.verdict.confidence,
            "margin": bb.verdict.margin,
            "reason": bb.verdict.reason,
        }
    hypotheses = []
    chosen_id = bb.verdict.chosen_hypothesis_id if bb.verdict else None
    for h in bb.ranked_hypotheses()[:top_k]:
        hypotheses.append({
            "id": h.id,
            "is_chosen": h.id == chosen_id,
            "root_node": h.root_node,
            "fault_class": h.fault_class,
            "statement": h.statement[:300],
            "confidence": h.confidence,
            "verified": h.verified,
            "uncertainty": h.uncertainty,
            "falsification_test": h.falsification_test,
            "rebuttals": h.rebuttals,
            "missing_evidence": h.missing_evidence,
            "evidence_refs": h.evidence_refs[:12],
            "components": h.components,
            "verification_details": h.verification_details,
            "downstream_nodes": (
                bb.tacg.topology.downstream(h.root_node)[:12]
                if bb.tacg else []
            ),
            "upstream_nodes": (
                bb.tacg.topology.upstream(h.root_node)[:12]
                if bb.tacg else []
            ),
        })
    evidence = [
        {
            "id": ev.id,
            "kind": ev.kind.value,
            "node": ev.node_ref,
            "summary": ev.summary[:180],
            "strength": ev.strength,
            "t": ev.payload.get("t"),
            "severity": ev.payload.get("severity", ""),
            "metric_family": ev.payload.get("metric_family", ""),
        }
        for ev in list(bb.evidence.values())[:60]
    ]
    return json.dumps(
        {
            "incident_id": bb.incident_id,
            "verdict": verdict,
            "valid_nodes": list(bb.tacg.topology.elements) if bb.tacg else [],
            "symptom_nodes": list(bb.tacg.symptom_nodes()) if bb.tacg else [],
            "hypotheses": hypotheses,
            "evidence": evidence,
            "existing_information_requests": [
                {
                    "node_ref": request.node_ref,
                    "evidence_kinds": [kind.value for kind in request.evidence_kinds],
                    "rationale": request.rationale,
                    "status": request.status,
                }
                for request in bb.information_requests[:12]
            ],
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _parse_counterfactual_audit(
    raw: str,
    bb: Blackboard,
) -> Optional[Tuple[LLMCounterfactualAudit, List[Tuple[int, InformationRequest]]]]:
    obj = _json_object(raw)
    rows = obj.get("checks", [])
    if not isinstance(rows, list):
        return None
    valid_hypotheses = set(bb.hypotheses)
    valid_evidence = set(bb.evidence)
    valid_nodes = set(bb.tacg.topology.elements) if bb.tacg else set()
    kind_by_value = {kind.value: kind for kind in EvidenceKind}
    allowed_kinds = {
        EvidenceKind.ALARM,
        EvidenceKind.LOG,
        EvidenceKind.KPI,
        EvidenceKind.TOPOLOGY,
    }
    allowed_statuses = {
        "passed",
        "warning",
        "contradicted",
        "needs_evidence",
    }
    default_delta = {
        "passed": 0.0,
        "warning": 0.05,
        "needs_evidence": 0.10,
        "contradicted": 0.20,
    }
    status_risk = {
        "passed": 0.0,
        "warning": 0.40,
        "needs_evidence": 0.55,
        "contradicted": 1.0,
    }
    checks: List[LLMCounterfactualCheck] = []
    pending_requests: List[Tuple[int, InformationRequest]] = []

    for row in rows:
        if not isinstance(row, dict):
            continue
        hyp_id = str(row.get("hypothesis_id", "")).strip()
        if hyp_id not in valid_hypotheses:
            continue
        status = str(row.get("status", "")).strip().lower()
        if status not in allowed_statuses:
            continue
        refs = [
            ref for ref in row.get("evidence_refs", [])
            if isinstance(ref, str) and ref in valid_evidence
        ]
        try:
            delta = max(
                0.0,
                min(0.25, float(row.get("uncertainty_delta", 0.0))),
            )
        except (TypeError, ValueError):
            delta = 0.0
        if status == "passed":
            delta = 0.0
        elif delta == 0.0:
            delta = default_delta[status]
        claim = str(row.get("claim", "")).strip()[:360]
        rationale = str(row.get("rationale", "")).strip()[:500]
        if not claim:
            claim = f"LLM counterfactual status={status}"
        if not rationale:
            rationale = "Validated counterfactual check from LLM stress tester."
        check_index = len(checks)
        checks.append(
            LLMCounterfactualCheck(
                hypothesis_id=hyp_id,
                status=status,
                claim=claim,
                rationale=rationale,
                evidence_refs=refs[:10],
                uncertainty_delta=round(delta, 4),
            )
        )

        request_rows = row.get("information_requests", [])
        if not isinstance(request_rows, list):
            continue
        for request_row in request_rows[:5]:
            if not isinstance(request_row, dict):
                continue
            node_ref = str(request_row.get("node_ref", "")).strip()
            if node_ref not in valid_nodes:
                continue
            kinds = []
            for value in request_row.get("evidence_kinds", []):
                kind = kind_by_value.get(str(value).strip().lower())
                if kind in allowed_kinds and kind not in kinds:
                    kinds.append(kind)
            if not kinds:
                kinds = [EvidenceKind.ALARM, EvidenceKind.LOG]
            try:
                ig = max(
                    0.0,
                    min(
                        1.0,
                        float(
                            request_row.get(
                                "expected_information_gain",
                                default_delta[status],
                            )
                        ),
                    ),
                )
            except (TypeError, ValueError):
                ig = default_delta[status]
            try:
                priority = max(1, min(9, int(request_row.get("priority", 2))))
            except (TypeError, ValueError):
                priority = 2
            request_rationale = str(
                request_row.get("rationale", "")
            ).strip()[:420]
            if not request_rationale:
                request_rationale = (
                    "LLM counterfactual audit requested this observation "
                    "to reduce residual RCA risk."
                )
            pending_requests.append(
                (
                    check_index,
                    InformationRequest(
                        node_ref=node_ref,
                        evidence_kinds=kinds,
                        rationale=request_rationale,
                        expected_information_gain=ig,
                        priority=priority,
                        hypothesis_id=hyp_id,
                    ),
                )
            )
    if not checks:
        return None
    try:
        model_risk = max(0.0, min(1.0, float(obj.get("overall_risk", 0.0))))
    except (TypeError, ValueError):
        model_risk = 0.0
    computed_risk = sum(status_risk[c.status] for c in checks) / len(checks)
    risk = max(model_risk, computed_risk)
    audit = LLMCounterfactualAudit(
        verdict_id=bb.verdict.id if bb.verdict else None,
        checks=checks[:8],
        overall_risk=round(risk, 4),
        robustness_score=round(max(0.0, 1.0 - risk), 4),
        summary=str(obj.get("summary", "")).strip()[:700],
    )
    if not audit.summary:
        audit.summary = "Validated LLM counterfactual stress test."
    return audit, pending_requests


class LLMHypothesisAgent:
    """Adds LLM-generated hypotheses to the blackboard.

    A backend is required. Invalid or empty structured output is rejected by
    guardrails and can fail the orchestration when this call site is required.
    """
    name = "llm_hypothesis_agent"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    @staticmethod
    def _aggregate_self_consistency(
        proposals_by_sample: List[List[Dict[str, Any]]],
        samples_requested: int,
    ) -> Optional[LLMSelfConsistencyVote]:
        buckets: Dict[tuple, Dict[str, Any]] = {}
        valid_samples = 0
        for proposals in proposals_by_sample:
            if proposals:
                valid_samples += 1
            seen_in_sample = set()
            for proposal in proposals:
                key = (proposal["root_node"], proposal["fault_class"])
                # A sample can rank the same branch more than once; count it
                # once so self-consistency measures agreement across samples.
                if key in seen_in_sample:
                    continue
                seen_in_sample.add(key)
                bucket = buckets.setdefault(
                    key,
                    {
                        "vote_count": 0,
                        "confidences": [],
                        "evidence_refs": [],
                        "rationales": [],
                    },
                )
                bucket["vote_count"] += 1
                try:
                    bucket["confidences"].append(
                        max(0.0, min(1.0, float(proposal.get("confidence", 0.0))))
                    )
                except (TypeError, ValueError):
                    bucket["confidences"].append(0.0)
                for ref in proposal["evidence_refs"]:
                    if ref not in bucket["evidence_refs"]:
                        bucket["evidence_refs"].append(ref)
                rationale = str(proposal.get("reasoning", "")).strip()
                if rationale and rationale not in bucket["rationales"]:
                    bucket["rationales"].append(rationale[:240])
        if not buckets:
            return None
        branches = []
        denom = max(1, samples_requested)
        for (root, fault), bucket in buckets.items():
            confidences = bucket["confidences"]
            mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
            branches.append(
                LLMSelfConsistencyBranch(
                    root_node=root,
                    fault_class=fault,
                    vote_count=bucket["vote_count"],
                    sample_support_rate=round(bucket["vote_count"] / denom, 4),
                    mean_confidence=round(mean_conf, 4),
                    evidence_refs=bucket["evidence_refs"][:10],
                    rationales=bucket["rationales"][:5],
                )
            )
        branches.sort(
            key=lambda item: (
                -item.sample_support_rate,
                -item.mean_confidence,
                item.root_node,
                item.fault_class,
            )
        )
        return LLMSelfConsistencyVote(
            samples_requested=samples_requested,
            samples_valid=valid_samples,
            branches=branches[:5],
        )

    def suggest(self, bb: Blackboard, raise_on_error: bool = False,
                max_suggestions: int = 5, primary: bool = True,
                samples: int = 1) -> int:
        """Propose hypotheses. Returns count of new hypotheses added."""
        if self.backend is None:
            raise LLMConfigurationError("LLMHypothesisAgent requires an LLM backend")

        context = _build_context(bb)
        sample_count = max(1, min(7, int(samples or 1)))
        proposals_by_sample: List[List[Dict[str, Any]]] = []
        for sample_index in range(sample_count):
            try:
                response = self.backend.complete(
                    SYSTEM_PROMPT,
                    context,
                    temperature=0.1 if sample_count == 1 else 0.25,
                    response_format={"type": "json_object"},
                )
            except Exception as e:
                bb.log("DIAGNOSIS", self.name, f"LLM suggestion failed: {e}")
                if raise_on_error:
                    raise LLMRequestError(f"LLM suggestion failed: {e}") from e
                continue
            proposals_by_sample.append(
                _parse_response(response, bb)[:max_suggestions]
            )

        if sample_count > 1:
            vote = self._aggregate_self_consistency(
                proposals_by_sample,
                samples_requested=sample_count,
            )
            if vote is not None:
                bb.llm_self_consistency = vote
                bb.log(
                    "DIAGNOSIS",
                    "llm_self_consistency",
                    (
                        f"LLM self-consistency aggregated {vote.samples_valid}/"
                        f"{vote.samples_requested} valid samples"
                    ),
                    branches=[
                        {
                            "root": branch.root_node,
                            "fault": branch.fault_class,
                            "support": branch.sample_support_rate,
                        }
                        for branch in vote.branches
                    ],
                )

        proposals = []
        seen_keys = set()
        for sample in proposals_by_sample:
            for proposal in sample:
                key = (proposal["root_node"], proposal["fault_class"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                proposals.append(proposal)
        proposals = proposals[:max_suggestions]
        if not proposals and raise_on_error:
            raise LLMRequestError("LLM hypothesis output contained no valid proposals")
        added = 0
        for p in proposals:
            refs = p["evidence_refs"]
            domains = sorted({bb.evidence[r].domain for r in refs
                              if r in bb.evidence}, key=lambda d: d.value)
            try:
                prior_conf = max(0.0, min(1.0, float(p.get("confidence", 0.0))))
            except (TypeError, ValueError):
                prior_conf = 0.0
            h = Hypothesis(
                root_node=p["root_node"],
                fault_class=p["fault_class"],
                statement=(f"[LLM-primary] {p['fault_class']} at {p['root_node']} "
                           f"({p.get('reasoning', 'evidence-grounded hypothesis')})"),
                source_agent=self.name,
                evidence_refs=refs,
                falsification_test=p.get("falsification_test", ""),
                domains_supporting=domains,
                components={"llm_prior": round(prior_conf, 3)} if prior_conf else {},
            )
            if bb.llm_self_consistency:
                for branch in bb.llm_self_consistency.branches:
                    if (
                        branch.root_node == h.root_node
                        and branch.fault_class == h.fault_class
                    ):
                        h.components["llm_consistency_support"] = (
                            branch.sample_support_rate
                        )
                        h.verification_details["llm_consistency_support"] = (
                            branch.sample_support_rate
                        )
                        break
            bb.add_hypothesis(h)
            added += 1
            bb.log("DIAGNOSIS", self.name,
                   f"LLM {'primary' if primary else 'auxiliary'} hypothesis: "
                   f"{p['root_node']} ({p['fault_class']}), citing {len(refs)} "
                   f"evidence items")

        if added:
            bb.log("DIAGNOSIS", self.name,
                   f"Added {added} LLM-first hypotheses (GVL/EWAC guarded)")
        return added


class LLMStructuredCriticAgent:
    """LLM-first adversarial critic for Grounded Arbitration.

    The critic can add falsification-oriented objections and missing-evidence
    notes, but it cannot verify, accept, or execute anything. All hypothesis and
    evidence IDs are validated before being written to the blackboard.
    """
    name = "llm_structured_critic"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    def critique(self, bb: Blackboard, raise_on_error: bool = False,
                 top_k: int = 5) -> int:
        if self.backend is None:
            raise LLMConfigurationError(
                "LLMStructuredCriticAgent requires an LLM backend"
            )
        try:
            raw = self.backend.complete(
                CRITIC_SYSTEM_PROMPT,
                _critic_context(bb, top_k=top_k),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("GROUNDED_ARBITRATION", self.name,
                   f"LLM structured critique failed: {exc}")
            if raise_on_error:
                raise LLMRequestError(
                    f"LLM structured critique failed: {exc}"
                ) from exc
            return 0

        critiques = _parse_critiques(raw, bb)
        if not critiques and raise_on_error:
            raise LLMRequestError("LLM structured critique output was empty/invalid")
        applied = 0
        for critique in critiques:
            h = bb.hypotheses[critique["hypothesis_id"]]
            support = critique["support"]
            if support:
                bb.add_argument(
                    Argument(
                        h.id,
                        "prosecute",
                        support,
                        self.name,
                        critique["evidence_refs"],
                    )
                )
            objections = critique["objections"]
            if objections:
                text = " ".join(objections)
                bb.add_argument(
                    Argument(
                        h.id,
                        "defend",
                        text,
                        self.name,
                        critique["evidence_refs"],
                    )
                )
                for objection in objections:
                    if objection not in h.rebuttals:
                        h.rebuttals.append(objection)
            for missing in critique["missing_evidence"]:
                if missing not in h.missing_evidence:
                    h.missing_evidence.append(missing)
            if critique["confidence_adjustment"]:
                h.components["llm_critic_adjustment"] = round(
                    critique["confidence_adjustment"], 3
                )
                h.verification_details["llm_critic_adjustment"] = round(
                    critique["confidence_adjustment"], 3
                )
            applied += 1

        if applied:
            bb.log(
                "GROUNDED_ARBITRATION",
                self.name,
                f"Applied {applied} LLM structured critiques",
            )
        return applied


class LLMEvidencePlannerAgent:
    """LLM-first active telemetry planner.

    The LLM proposes which node/modality to query next; this class validates
    node IDs, evidence kinds and hypothesis IDs before writing typed
    InformationRequest artifacts to the blackboard.
    """
    name = "llm_evidence_planner"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    def request(self, bb: Blackboard, raise_on_error: bool = False,
                top_k: int = 5) -> int:
        if self.backend is None:
            raise LLMConfigurationError(
                "LLMEvidencePlannerAgent requires an LLM backend"
            )
        try:
            raw = self.backend.complete(
                REQUEST_SYSTEM_PROMPT,
                _request_context(bb, top_k=top_k),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("EVIDENCE", self.name,
                   f"LLM evidence planning failed: {exc}")
            if raise_on_error:
                raise LLMRequestError(
                    f"LLM evidence planning failed: {exc}"
                ) from exc
            return 0

        requests = _parse_requests(raw, bb)
        if not requests and raise_on_error:
            raise LLMRequestError("LLM evidence planner output had no valid requests")
        added = 0
        before = len(bb.information_requests)
        for request in requests:
            bb.add_information_request(request)
        added = max(0, len(bb.information_requests) - before)
        if requests:
            bb.information_requests.sort(
                key=lambda r: (-r.expected_information_gain, r.priority)
            )
            bb.log(
                "EVIDENCE",
                self.name,
                f"LLM planned {len(requests)} active telemetry requests "
                f"({added} new after merge)",
            )
        return len(requests)


class LLMArbitrationAdvisorAgent:
    """LLM consensus-side ranking advisor.

    Advice is stored as a validated artifact and used as a small EWAC component.
    It cannot override GVL, uncertainty, margin, or diagnostic triage gates.
    """
    name = "llm_arbitration_advisor"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    def advise(self, bb: Blackboard, raise_on_error: bool = False,
               top_k: int = 5) -> bool:
        if self.backend is None:
            raise LLMConfigurationError(
                "LLMArbitrationAdvisorAgent requires an LLM backend"
            )
        try:
            raw = self.backend.complete(
                ARBITRATION_SYSTEM_PROMPT,
                _arbitration_context(bb, top_k=top_k),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("GROUNDED_ARBITRATION", self.name,
                   f"LLM arbitration advice failed: {exc}")
            if raise_on_error:
                raise LLMRequestError(
                    f"LLM arbitration advice failed: {exc}"
                ) from exc
            return False
        advice = _parse_arbitration_advice(raw, bb)
        if advice is None:
            bb.log("GROUNDED_ARBITRATION", self.name,
                   "LLM arbitration advice rejected: no valid rankings")
            if raise_on_error:
                raise LLMRequestError(
                    "LLM arbitration advice rejected: no valid rankings"
                )
            return False
        bb.llm_arbitration_advice = advice
        top = advice.rankings[0]
        h = bb.hypotheses[top.hypothesis_id]
        bb.log(
            "GROUNDED_ARBITRATION",
            self.name,
            (
                f"LLM arbitration advisor ranked {h.root_node}/"
                f"{h.fault_class} first with confidence={top.confidence:.2f}"
            ),
            rankings=len(advice.rankings),
        )
        return True


class LLMCounterfactualAuditAgent:
    """LLM stress-test before operator handoff.

    This is a safety/quality agent: it can only add rebuttals, raise
    uncertainty and request more telemetry. It cannot lower uncertainty,
    increase confidence, accept a verdict, or authorize network changes.
    """
    name = "llm_counterfactual_auditor"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    def audit(self, bb: Blackboard, raise_on_error: bool = False,
              top_k: int = 5) -> bool:
        if self.backend is None:
            raise LLMConfigurationError(
                "LLMCounterfactualAuditAgent requires an LLM backend"
            )
        if not bb.verdict or not bb.hypotheses:
            return False
        try:
            raw = self.backend.complete(
                COUNTERFACTUAL_SYSTEM_PROMPT,
                _counterfactual_context(bb, top_k=top_k),
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            bb.log("GROUNDED_ARBITRATION", self.name,
                   f"LLM counterfactual audit failed: {exc}")
            if raise_on_error:
                raise LLMRequestError(
                    f"LLM counterfactual audit failed: {exc}"
                ) from exc
            return False

        parsed = _parse_counterfactual_audit(raw, bb)
        if parsed is None:
            bb.log("GROUNDED_ARBITRATION", self.name,
                   "LLM counterfactual audit rejected: no valid checks")
            if raise_on_error:
                raise LLMRequestError(
                    "LLM counterfactual audit rejected: no valid checks"
                )
            return False
        audit, pending_requests = parsed
        for check_index, request in pending_requests:
            request_id = bb.add_information_request(request)
            if check_index < len(audit.checks):
                audit.checks[check_index].information_request_ids.append(request_id)
        bb.llm_counterfactual_audit = audit

        tightened = False
        for check in audit.checks:
            h = bb.hypotheses.get(check.hypothesis_id)
            if h is None:
                continue
            if check.status == "passed":
                continue
            tightened = True
            message = (
                f"LLM counterfactual {check.status}: "
                f"{check.claim} — {check.rationale}"
            )
            if message not in h.rebuttals:
                h.rebuttals.append(message)
            if check.status in {"needs_evidence", "warning", "contradicted"}:
                missing = check.claim
                if missing not in h.missing_evidence:
                    h.missing_evidence.append(missing)
            before = h.uncertainty
            h.uncertainty = min(1.0, h.uncertainty + check.uncertainty_delta)
            h.verification_details["llm_counterfactual_uncertainty_delta"] = (
                round(h.uncertainty - before, 4)
            )
        bb.log(
            "GROUNDED_ARBITRATION",
            self.name,
            (
                f"LLM counterfactual audit stored {len(audit.checks)} checks "
                f"(risk={audit.overall_risk:.2f}, "
                f"robustness={audit.robustness_score:.2f})"
            ),
            tightened=tightened,
        )
        return tightened
