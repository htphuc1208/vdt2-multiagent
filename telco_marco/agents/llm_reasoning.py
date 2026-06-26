"""LLM-augmented hypothesis generation (structured output).

This module gives the LLM an ACTIVE reasoning role — not just narration. When a
real LLM backend is available, it proposes new hypothesis candidates using
structured JSON output. Crucially:

  * Every proposed root must reference existing evidence on the blackboard.
  * Every proposal still passes through the Verifier (GVL) before EWAC scoring.
  * The LLM cannot invent facts; it can only SUGGEST connections between
    existing evidence items that the deterministic CausalAnalyst might miss.

With MockLLM, this step is a no-op (deterministic mode already covers all
candidates). With a real LLM, it adds value on complex incidents where the
causal graph is ambiguous.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import EvidenceKind, Hypothesis
from telco_marco.llm.backend import LLMBackend, MockLLM


SYSTEM_PROMPT = """\
You are a telecom NOC root-cause analyst. Given the evidence items and topology
below, propose up to 2 additional root-cause hypotheses that the rule-based
analyst might have missed. Each hypothesis MUST:
  1. Name a specific NE (node) that exists in the topology.
  2. Cite at least 2 evidence IDs from the provided list.
  3. State a falsification test (how to disprove it).

Respond ONLY with a JSON array of objects:
[{"root_node": "...", "fault_class": "...", "evidence_refs": ["ev-...", ...],
  "reasoning": "...", "falsification_test": "..."}]

If you have no additional suggestions beyond the existing hypotheses, return [].
Do NOT invent evidence IDs that are not in the provided list.
"""


def _build_context(bb: Blackboard) -> str:
    """Serialize blackboard state into a compact context for the LLM."""
    topo_nodes = list(bb.tacg.topology.elements.keys()) if bb.tacg else []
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
    existing = [{"root_node": h.root_node, "fault_class": h.fault_class}
                for h in bb.hypotheses.values()]
    ctx = {
        "topology_nodes": topo_nodes,
        "evidence": evidence_items[:30],  # cap for context window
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
        proposals = json.loads(text)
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
            "reasoning": p.get("reasoning", ""),
            "falsification_test": p.get("falsification_test", ""),
        })

    return validated[:2]  # cap at 2 suggestions


class LLMHypothesisAgent:
    """Augments the deterministic CausalAnalyst with LLM-generated hypotheses.

    Only active when a real LLM backend is provided. With MockLLM, this agent
    is a no-op (the deterministic pipeline already covers all candidates).
    """
    name = "llm_hypothesis_agent"

    def __init__(self, backend: Optional[LLMBackend] = None):
        self.backend = backend

    def suggest(self, bb: Blackboard, raise_on_error: bool = False) -> int:
        """Propose additional hypotheses. Returns count of new hypotheses added."""
        if self.backend is None or isinstance(self.backend, MockLLM):
            return 0  # deterministic mode — no LLM suggestions needed

        context = _build_context(bb)
        try:
            response = self.backend.complete(SYSTEM_PROMPT, context, temperature=0.3)
        except Exception as e:
            bb.log("DIAGNOSIS", self.name, f"LLM suggestion failed: {e}")
            if raise_on_error:
                raise
            return 0

        proposals = _parse_response(response, bb)
        added = 0
        for p in proposals:
            total = len(bb.tacg.symptom_nodes()) if bb.tacg else 0
            explained = bb.tacg.explained_symptoms(p["root_node"]) if bb.tacg else set()
            refs = p["evidence_refs"]
            domains = sorted({bb.evidence[r].domain for r in refs
                              if r in bb.evidence}, key=lambda d: d.value)
            h = Hypothesis(
                root_node=p["root_node"],
                fault_class=p["fault_class"],
                statement=(f"[LLM-suggested] {p['fault_class']} at {p['root_node']} "
                           f"({p.get('reasoning', 'additional hypothesis')})"),
                source_agent=self.name,
                evidence_refs=refs,
                falsification_test=p.get("falsification_test", ""),
                domains_supporting=domains,
            )
            bb.add_hypothesis(h)
            added += 1
            bb.log("DIAGNOSIS", self.name,
                   f"LLM proposed hypothesis: {p['root_node']} ({p['fault_class']}), "
                   f"citing {len(refs)} evidence items")

        if added:
            bb.log("DIAGNOSIS", self.name,
                   f"Added {added} LLM-suggested hypotheses (will pass through GVL)")
        return added
