"""LLM-driven adversarial debate transcript.

This layer renders the structured Prosecutor/Defender/Judge exchange into a
natural-language transcript. It works with BOTH backends:

  * MockLLM  -> deterministic, fact-grounded narration (offline, reproducible)
  * OpenAILLM / DeepSeekLLM -> real generative debate turns, still grounded

Crucially, the transcript is *grounded*: every turn is built from blackboard
artifacts (evidence refs, EWAC sub-scores, rebuttals), so even the generative
backend cannot invent facts that aren't on the blackboard. The transcript is a
human-readable view of the EWAC decision, not an independent reasoning channel.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import EvidenceKind, Hypothesis
from telco_marco.llm.backend import LLMBackend, get_backend


@dataclass
class DebateTurn:
    speaker: str            # prosecutor | defender | judge
    hypothesis_id: str
    text: str


@dataclass
class DebateTranscript:
    turns: List[DebateTurn] = field(default_factory=list)

    def add(self, speaker: str, hyp_id: str, text: str) -> None:
        self.turns.append(DebateTurn(speaker, hyp_id, text))

    def render(self) -> str:
        icon = {"prosecutor": "⚖️ PROSECUTOR", "defender": "🛡️ DEFENDER",
                "judge": "👨\u200d⚖️ JUDGE"}
        lines = []
        for t in self.turns:
            lines.append(f"  {icon.get(t.speaker, t.speaker.upper()):<16} "
                         f"[{t.hypothesis_id}] {t.text}")
        return "\n".join(lines)


def _evidence_brief(bb: Blackboard, h: Hypothesis, limit: int = 5) -> List[str]:
    out = []
    for e in bb.evidence_for(h.evidence_refs)[:limit]:
        out.append(f"{e.kind.value}: {e.summary}")
    return out


def _hyp_context(bb: Blackboard, h: Hypothesis) -> dict:
    ev = bb.evidence_for(h.evidence_refs)
    alarms = [e for e in ev if e.kind == EvidenceKind.ALARM]
    t_root = min((e.payload.get("t", 999) for e in alarms
                  if e.node_ref == h.root_node), default=None)
    return {
        "root_node": h.root_node,
        "fault_class": h.fault_class,
        "statement": h.statement,
        "n_ev": len(ev),
        "t_root": t_root,
        "domains": [d.value for d in h.domains_supporting],
        "explained": len(bb.tacg.explained_symptoms(h.root_node)) if bb.tacg else 0,
        "total": len(bb.tacg.symptom_nodes()) if bb.tacg else 0,
        "evidence": _evidence_brief(bb, h),
        "components": h.components,
        "rebuttals": h.rebuttals,
        "verified": h.verified,
        "confidence": h.confidence,
        "uncertainty": h.uncertainty,
        "missing_evidence": h.missing_evidence,
    }


_PROSECUTOR_SYS = (
    "You are the PROSECUTOR agent in a telecom incident root-cause debate. "
    "Argue concisely (<=2 sentences) FOR the given hypothesis using ONLY the "
    "cited evidence. Emphasize temporal precedence and cross-domain corroboration. "
    "Do not invent facts.")
_DEFENDER_SYS = (
    "You are the DEFENDER/SKEPTIC agent. In <=2 sentences, raise the strongest "
    "objections to the hypothesis using ONLY the listed rebuttals/evidence. "
    "If no valid objection exists, say so. Do not invent facts.")
_JUDGE_SYS = (
    "You are the JUDGE. In <=2 sentences, explain the verdict for the top "
    "hypothesis based on its EWAC sub-scores, verification status, and margin. "
    "Do not invent facts.")


class DebateModerator:
    """Builds a grounded debate transcript over the top hypotheses."""

    def __init__(self, backend: Optional[LLMBackend] = None, top_k: int = 3,
                 strict: bool = False):
        self.backend = backend or get_backend()
        self.top_k = top_k
        self.strict = strict

    def _narrate(self, kind: str, ctx: dict, sys: str) -> str:
        # Prefer a structured narrate() helper if the backend provides one
        # (both MockLLM and OpenAILLM do); else fall back to complete().
        narrate = getattr(self.backend, "narrate", None)
        if narrate is not None:
            try:
                return narrate(kind, ctx)
            except Exception:
                if self.strict:
                    raise
        return self.backend.complete(sys, json.dumps(ctx))

    def run(self, bb: Blackboard) -> DebateTranscript:
        tr = DebateTranscript()
        ranked = bb.ranked_hypotheses()[: self.top_k]
        for h in ranked:
            ctx = _hyp_context(bb, h)
            tr.add("prosecutor", h.id, self._narrate("prosecute", ctx, _PROSECUTOR_SYS))
            tr.add("defender", h.id, self._narrate("defend", ctx, _DEFENDER_SYS))
        # Judge speaks once, on the verdict
        if bb.verdict and bb.verdict.chosen_hypothesis_id:
            top = bb.hypotheses.get(bb.verdict.chosen_hypothesis_id)
            if top:
                jctx = _hyp_context(bb, top)
                jctx.update({"accepted": bb.verdict.accepted,
                             "conf": bb.verdict.confidence,
                             "margin": bb.verdict.margin})
                tr.add("judge", top.id, self._narrate("verdict", jctx, _JUDGE_SYS))
        return tr
