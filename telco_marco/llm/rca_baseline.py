"""A strong direct-LLM RCA baseline with grounded structured output.

Unlike the heuristic baselines, this gives one capable LLM the full incident
snapshot and topology. The output is still validated: the root must exist and
all cited evidence IDs must be real. Invalid or under-evidenced answers abstain.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List

from telco_marco.data.generator import Incident
from telco_marco.llm.backend import LLMBackend


SYSTEM_PROMPT = """\
You are a senior telecom NOC engineer performing root-cause analysis.
Use only the supplied topology and telemetry. Return exactly one JSON object:
{"root_node":"NODE or ABSTAIN","fault_class":"class or unknown_fault",
 "confidence":0.0,"evidence_refs":["A0","K0","L0"],"reason":"short"}

Rules:
- Trace symptoms upstream; do not mistake a downstream symptom for the cause.
- Cite at least two supplied evidence IDs for a diagnosis.
- If decisive root evidence is missing or alternatives cannot be separated,
  set root_node to ABSTAIN and confidence <= 0.5.
- Never invent a node, evidence ID, alarm, KPI, or log.
"""


COT_SYSTEM_PROMPT = """\
You are a senior telecom NOC engineer. Think through the root cause privately
from the supplied topology and telemetry, then return exactly one JSON object:
{"root_node":"NODE or ABSTAIN","fault_class":"class or unknown_fault",
 "confidence":0.0,"evidence_refs":["A0","K0","L0"],"reason":"short"}

Rules:
- Do not include chain-of-thought or hidden reasoning in the answer.
- Cite at least two real evidence IDs for a diagnosis.
- Abstain if the root is not directly supported by supplied evidence.
- Never invent nodes, evidence IDs, alarms, KPI, logs, or tool output.
"""


REACT_SYSTEM_PROMPT = """\
You are a single ReAct-style RCA agent with read-only tools already summarized
in the incident context. Use the topology, alarms, KPI, and logs as observations.
Return exactly one final JSON object:
{"root_node":"NODE or ABSTAIN","fault_class":"class or unknown_fault",
 "confidence":0.0,"evidence_refs":["A0","K0","L0"],"reason":"short"}

Rules:
- You may mention only supplied observations through evidence IDs.
- Cite at least two real evidence IDs for a diagnosis.
- Abstain if additional tools would be needed to separate alternatives.
- Never invent an action, node, evidence ID, alarm, KPI, or log.
"""


@dataclass
class DirectLLMPrediction:
    root_node: str
    fault_class: str
    confidence: float
    evidence_refs: List[str]
    reason: str = ""

    @property
    def abstained(self) -> bool:
        return self.root_node == "ABSTAIN"


def _context(inc: Incident) -> tuple[str, set]:
    evidence = []
    valid_ids = set()
    for i, alarm in enumerate(inc.alarms):
        eid = f"A{i}"
        valid_ids.add(eid)
        evidence.append({
            "id": eid, "kind": "alarm", "node": alarm.ne_id,
            "type": alarm.alarm_type, "severity": alarm.severity, "t": alarm.t,
        })
    for i, kpi in enumerate(inc.kpis):
        eid = f"K{i}"
        valid_ids.add(eid)
        evidence.append({
            "id": eid, "kind": "kpi", "node": kpi.ne_id, "name": kpi.kpi,
            "baseline": kpi.baseline, "value": kpi.value, "t": kpi.t,
        })
    for i, log in enumerate(inc.logs):
        eid = f"L{i}"
        valid_ids.add(eid)
        evidence.append({
            "id": eid, "kind": "log", "node": log.ne_id,
            "severity": log.severity, "message": log.template, "t": log.t,
        })
    topology = [
        {
            "id": node.id,
            "domain": node.domain.value,
            "type": node.ne_type,
            "parents": node.parents,
        }
        for node in inc.topology.elements.values()
    ]
    return json.dumps(
        {"title": inc.title, "topology": topology, "evidence": evidence},
        ensure_ascii=False,
    ), valid_ids


def _json_object(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        value = json.loads(text[start:end + 1])
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, ValueError):
        return {}


def _predict_with_prompt(
    inc: Incident,
    backend: LLMBackend,
    system_prompt: str,
) -> DirectLLMPrediction:
    context, valid_evidence = _context(inc)
    raw = backend.complete(system_prompt, context, temperature=0.0)
    obj = _json_object(raw)
    root = str(obj.get("root_node", "ABSTAIN"))
    refs = [
        ref for ref in obj.get("evidence_refs", [])
        if isinstance(ref, str) and ref in valid_evidence
    ]
    valid_nodes = set(inc.topology.elements)
    try:
        confidence = max(0.0, min(1.0, float(obj.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    if root == "ABSTAIN":
        return DirectLLMPrediction(
            "ABSTAIN", "unknown_fault", min(confidence, 0.5), refs,
            str(obj.get("reason", "")),
        )
    if root not in valid_nodes or len(set(refs)) < 2:
        return DirectLLMPrediction(
            "ABSTAIN", "unknown_fault", 0.0, refs,
            "invalid or under-evidenced LLM output",
        )
    return DirectLLMPrediction(
        root,
        str(obj.get("fault_class", "unknown_fault")),
        confidence,
        refs,
        str(obj.get("reason", "")),
    )


def predict_direct_llm(
    inc: Incident, backend: LLMBackend
) -> DirectLLMPrediction:
    return _predict_with_prompt(inc, backend, SYSTEM_PROMPT)


def predict_cot_llm(
    inc: Incident, backend: LLMBackend
) -> DirectLLMPrediction:
    return _predict_with_prompt(inc, backend, COT_SYSTEM_PROMPT)


def predict_react_single_agent(
    inc: Incident, backend: LLMBackend
) -> DirectLLMPrediction:
    return _predict_with_prompt(inc, backend, REACT_SYSTEM_PROMPT)
