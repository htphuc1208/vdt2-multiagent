"""EDGAR orchestrator: Evidence -> Diagnosis -> Grounded Arbitration ->
Remediation & validation, with iterative re-diagnosis.

This is the state machine that drives the TELCO-MARCO multi-agent loop over the
shared blackboard.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from telco_marco.agents.action import (RemediationPlannerAgent, RiskSafetyAgent,
                                       ValidationAgent)
from telco_marco.agents.consensus import EWACConfig, JudgeAgent
from telco_marco.agents.perception import run_perception
from telco_marco.agents.reasoning import (CausalAnalystAgent, DefenderAgent,
                                         EvidenceAcquisitionAgent,
                                         HypothesisGeneratorAgent,
                                         ProsecutorAgent, VerifierAgent)
from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import Verdict
from telco_marco.core.tacg import build_tacg_from_incident
from telco_marco.data.adapters import ActiveTelemetryProvider
from telco_marco.data.generator import Incident
from telco_marco.data.knowledge import KnowledgeBase
from telco_marco.llm.backend import LLMBackend, LLMRequestError


@dataclass
class OrchestratorResult:
    blackboard: Blackboard
    verdict: Optional[Verdict]
    correct_root: bool
    correct_fault_class: bool


class EDGAROrchestrator:
    def __init__(self, kb: Optional[KnowledgeBase] = None,
                 ewac: Optional[EWACConfig] = None,
                 max_iterations: int = 2,
                 auto_approve: bool = True,
                 llm_backend: Optional[LLMBackend] = None,
                 strict_llm: bool = False,
                 evidence_provider: Optional[ActiveTelemetryProvider] = None):
        self.kb = kb or KnowledgeBase()
        self.ewac = ewac or EWACConfig()
        self.max_iterations = max_iterations
        self.auto_approve = auto_approve
        self.llm_backend = llm_backend
        self.strict_llm = strict_llm
        self.evidence_provider = evidence_provider

    @staticmethod
    def _telemetry_fingerprint(inc: Incident):
        return (
            tuple((a.id, a.ne_id, a.alarm_type, a.severity, a.t)
                  for a in inc.alarms),
            tuple((k.ne_id, k.kpi, k.value, k.t) for k in inc.kpis),
            tuple((l.ne_id, l.template, l.severity, l.t) for l in inc.logs),
        )

    def run(self, inc: Incident) -> OrchestratorResult:
        bb = Blackboard(incident_id=inc.incident_id)
        bb.log("START", "coordinator",
               f"Incident {inc.incident_id}: {inc.title}")

        # (E) EVIDENCE -------------------------------------------------------
        run_perception(bb, inc)
        bb.tacg = build_tacg_from_incident(inc)
        bb.log("EVIDENCE", "coordinator",
               f"TACG built: {len(bb.tacg.symptom_nodes())} symptom nodes")

        verdict = None
        top_n = 3
        for it in range(1, self.max_iterations + 1):
            bb.iteration = it
            # reset hypotheses each iteration (re-diagnosis)
            bb.hypotheses.clear()

            # (D) DIAGNOSIS --------------------------------------------------
            candidates = CausalAnalystAgent().analyze(bb)
            HypothesisGeneratorAgent(self.kb).generate(bb, candidates, top_n=top_n)

            # LLM-augmented hypothesis suggestion (active reasoning role).
            # No-op with MockLLM; with a real backend it proposes additional
            # evidence-grounded hypotheses that still pass through the Verifier.
            try:
                from telco_marco.agents.llm_reasoning import LLMHypothesisAgent
                LLMHypothesisAgent(self.llm_backend).suggest(
                    bb, raise_on_error=self.strict_llm
                )
            except Exception as e:
                bb.log("DIAGNOSIS", "llm_hypothesis_agent",
                       f"LLM hypothesis suggestion skipped: {e}")
                if self.strict_llm:
                    raise LLMRequestError(
                        f"hypothesis generation failed: {e}"
                    ) from e

            # (G) GROUNDED ARBITRATION ---------------------------------------
            pros, defn, ver = ProsecutorAgent(), DefenderAgent(), VerifierAgent()
            for h in list(bb.hypotheses.values()):
                pros.argue(bb, h)
                defn.argue(bb, h)
                ver.verify(bb, h, inc)
            verdict = JudgeAgent(self.kb, self.ewac).adjudicate(bb)

            if verdict.accepted:
                break

            requests = EvidenceAcquisitionAgent().request(bb)
            if self.evidence_provider is not None and it < self.max_iterations:
                before = self._telemetry_fingerprint(inc)
                acquisition = self.evidence_provider.acquire(inc, requests)
                fulfilled = set(acquisition.fulfilled_request_ids)
                for request in bb.information_requests:
                    if request.id in fulfilled:
                        request.status = "fulfilled"
                after = self._telemetry_fingerprint(acquisition.incident)
                if after != before:
                    inc = acquisition.incident
                    run_perception(bb, inc)
                    bb.tacg = build_tacg_from_incident(inc)
                    bb.log(
                        "EVIDENCE",
                        "coordinator",
                        "Active telemetry acquisition added new observations; "
                        "re-entering diagnosis",
                        fulfilled_requests=len(fulfilled),
                        note=acquisition.note,
                    )

            # widen search and iterate (collect more candidates)
            if candidates:
                top_n = min(top_n + 2, len(candidates))
            bb.log("DIAGNOSIS", "coordinator",
                   f"Iteration {it} inconclusive; widening to top_n={top_n}")

        # Ensure a final abstention always includes actionable next observations.
        if verdict and not verdict.accepted and not bb.information_requests:
            EvidenceAcquisitionAgent().request(bb)

        # LLM-driven debate transcript (grounded view of the EWAC decision)
        try:
            from telco_marco.agents.debate import DebateModerator
            bb.debate_transcript = DebateModerator(
                backend=self.llm_backend, top_k=top_n, strict=self.strict_llm
            ).run(bb).render()
            bb.log("GROUNDED_ARBITRATION", "debate_moderator",
                   "Generated grounded LLM debate transcript")
        except Exception as e:
            bb.log("GROUNDED_ARBITRATION", "debate_moderator",
                   f"Debate transcript skipped: {e}")
            if self.strict_llm:
                raise LLMRequestError(
                    f"debate generation failed: {e}"
                ) from e

        # (A) ACTION + (R) REMEDIATION --------------------------------------
        if verdict and verdict.chosen_hypothesis_id and verdict.accepted:
            h = bb.hypotheses[verdict.chosen_hypothesis_id]
            plan = RemediationPlannerAgent(self.kb).plan(bb, h)
            if plan:
                affected = bb.tacg.topology.downstream(h.root_node)
                RiskSafetyAgent().assess(bb, plan, blast_radius=len(affected),
                                         auto_approve=self.auto_approve)
                ValidationAgent().validate(bb, h, inc, auto_approve=self.auto_approve)
        else:
            bb.log("ACTION", "coordinator",
                   "No accepted root cause; escalating ranked shortlist to human.")

        # evaluation labels
        correct_root = correct_fc = False
        if verdict and verdict.chosen_hypothesis_id:
            h = bb.hypotheses[verdict.chosen_hypothesis_id]
            truth_roots = set(inc.ground_truth_roots or [inc.ground_truth_root])
            correct_root = h.root_node in truth_roots
            truth_fault_classes = set(inc.meta.get("concurrent_fault_classes", []))
            if not truth_fault_classes and inc.ground_truth_fault_class:
                truth_fault_classes = {inc.ground_truth_fault_class}
            correct_fc = h.fault_class in truth_fault_classes

        return OrchestratorResult(bb, verdict, correct_root, correct_fc)
