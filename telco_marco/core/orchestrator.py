"""EDGAR orchestrator: Evidence -> Diagnosis -> Grounded Arbitration ->
Remediation & validation, with iterative re-diagnosis.

This is the state machine that drives the TELCO-MARCO multi-agent loop over the
shared blackboard.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from telco_marco.agents.action import (ProcedureFlowAgent,
                                       LLMRemediationPlannerAgent,
                                       LLMProvisionalSOPDraftAgent,
                                       LLMRiskReviewerAgent,
                                       RemediationPlannerAgent,
                                       RiskSafetyAgent, ToolExecutionAgent,
                                       ValidationAgent)
from telco_marco.agents.consensus import EWACConfig, JudgeAgent
from telco_marco.agents.diagnostic_tools import DiagnosticToolAgent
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
                 llm_samples: int = 1,
                 evidence_provider: Optional[ActiveTelemetryProvider] = None,
                 enable_debate: bool = True,
                 enable_action_llm: bool = True,
                 enable_operator_brief: bool = True,
                 enable_llm_evidence_planner: bool = True):
        self.kb = kb or KnowledgeBase()
        self.ewac = ewac or EWACConfig()
        self.max_iterations = max_iterations
        self.auto_approve = auto_approve
        self.llm_backend = llm_backend
        self.strict_llm = strict_llm
        self.llm_samples = max(1, min(7, int(llm_samples or 1)))
        self.evidence_provider = evidence_provider
        self.enable_debate = enable_debate
        self.enable_action_llm = enable_action_llm
        self.enable_operator_brief = enable_operator_brief
        self.enable_llm_evidence_planner = enable_llm_evidence_planner

    @staticmethod
    def _telemetry_fingerprint(inc: Incident):
        return (
            tuple((a.id, a.ne_id, a.alarm_type, a.severity, a.t)
                  for a in inc.alarms),
            tuple((k.ne_id, k.kpi, k.value, k.t) for k in inc.kpis),
            tuple((l.ne_id, l.template, l.severity, l.t) for l in inc.logs),
        )

    def _request_evidence(self, bb: Blackboard, top_k: int):
        added = 0
        if self.enable_llm_evidence_planner:
            try:
                from telco_marco.agents.llm_reasoning import LLMEvidencePlannerAgent
                added = LLMEvidencePlannerAgent(self.llm_backend).request(
                    bb,
                    raise_on_error=self.strict_llm,
                    top_k=top_k,
                )
            except Exception as e:
                bb.log("EVIDENCE", "llm_evidence_planner",
                       f"LLM evidence planning skipped: {e}")
                if self.strict_llm:
                    raise LLMRequestError(
                        f"evidence planning failed: {e}"
                    ) from e
        else:
            bb.log("EVIDENCE", "llm_evidence_planner",
                   "LLM evidence planning skipped by runtime profile")
        if added == 0:
            EvidenceAcquisitionAgent().request(bb)
        return bb.information_requests

    def run(self, inc: Incident) -> OrchestratorResult:
        bb = Blackboard(incident_id=inc.incident_id)
        bb.log("START", "coordinator",
               f"Incident {inc.incident_id}: {inc.title}")

        # (E) EVIDENCE -------------------------------------------------------
        bb.tacg = build_tacg_from_incident(inc)
        try:
            run_perception(
                bb,
                inc,
                llm_backend=self.llm_backend,
                strict_llm=self.strict_llm,
            )
        except Exception as e:
            bb.log("EVIDENCE", "coordinator", f"Perception skipped: {e}")
            if self.strict_llm:
                raise LLMRequestError(f"perception/fusion failed: {e}") from e
            raise
        bb.log("EVIDENCE", "coordinator",
               f"TACG built: {len(bb.tacg.symptom_nodes())} symptom nodes")

        verdict = None
        top_n = 3
        for it in range(1, self.max_iterations + 1):
            bb.iteration = it
            # reset hypotheses each iteration (re-diagnosis)
            bb.hypotheses.clear()

            # (D) DIAGNOSIS --------------------------------------------------
            DiagnosticToolAgent(self.kb).run(bb, top_k=max(8, top_n + 3))
            # LLM-first hypothesis generation. With a real backend (DeepSeek/
            # OpenAI-compatible), this is the primary diagnostic pass. The
            # deterministic causal analyst is retained as a guardrail/fallback
            # only when the LLM yields too few valid, evidence-cited candidates.
            llm_added = 0
            try:
                from telco_marco.agents.llm_reasoning import LLMHypothesisAgent
                llm_added = LLMHypothesisAgent(self.llm_backend).suggest(
                    bb,
                    raise_on_error=self.strict_llm,
                    max_suggestions=max(top_n, 5),
                    primary=True,
                    samples=self.llm_samples,
                )
            except Exception as e:
                bb.log("DIAGNOSIS", "llm_hypothesis_agent",
                       f"LLM hypothesis suggestion skipped: {e}")
                if self.strict_llm:
                    raise LLMRequestError(
                        f"hypothesis generation failed: {e}"
                    ) from e
            candidates = []
            if llm_added < top_n:
                candidates = CausalAnalystAgent().analyze(bb)
                HypothesisGeneratorAgent(self.kb).generate(
                    bb, candidates, top_n=top_n - llm_added
                )
            else:
                bb.log(
                    "DIAGNOSIS",
                    "coordinator",
                    (
                        f"LLM-first diagnosis produced {llm_added} valid "
                        "hypotheses; deterministic generator kept as guardrail"
                    ),
                )

            # (G) GROUNDED ARBITRATION ---------------------------------------
            pros, defn, ver = ProsecutorAgent(), DefenderAgent(), VerifierAgent()
            for h in list(bb.hypotheses.values()):
                pros.argue(bb, h)
                defn.argue(bb, h)
                ver.verify(bb, h, inc)
            try:
                from telco_marco.agents.llm_reasoning import LLMStructuredCriticAgent
                LLMStructuredCriticAgent(self.llm_backend).critique(
                    bb,
                    raise_on_error=self.strict_llm,
                    top_k=top_n,
                )
            except Exception as e:
                bb.log("GROUNDED_ARBITRATION", "llm_structured_critic",
                       f"LLM structured critique skipped: {e}")
                if self.strict_llm:
                    raise LLMRequestError(
                        f"structured critique failed: {e}"
                    ) from e
            try:
                from telco_marco.agents.llm_reasoning import LLMArbitrationAdvisorAgent
                LLMArbitrationAdvisorAgent(self.llm_backend).advise(
                    bb,
                    raise_on_error=self.strict_llm,
                    top_k=top_n,
                )
            except Exception as e:
                bb.log("GROUNDED_ARBITRATION", "llm_arbitration_advisor",
                       f"LLM arbitration advice skipped: {e}")
                if self.strict_llm:
                    raise LLMRequestError(
                        f"arbitration advice failed: {e}"
                    ) from e
            verdict = JudgeAgent(self.kb, self.ewac).adjudicate(bb)

            if verdict.accepted:
                try:
                    from telco_marco.agents.llm_reasoning import LLMCounterfactualAuditAgent
                    tightened = LLMCounterfactualAuditAgent(
                        self.llm_backend
                    ).audit(
                        bb,
                        raise_on_error=self.strict_llm,
                        top_k=top_n,
                    )
                    if tightened:
                        verdict = JudgeAgent(self.kb, self.ewac).adjudicate(bb)
                        bb.log(
                            "GROUNDED_ARBITRATION",
                            "coordinator",
                            (
                                "Re-adjudicated after LLM counterfactual "
                                "stress-test tightened uncertainty"
                            ),
                            accepted=verdict.accepted,
                            confidence=verdict.confidence,
                        )
                except Exception as e:
                    bb.log("GROUNDED_ARBITRATION", "llm_counterfactual_auditor",
                           f"LLM counterfactual audit skipped: {e}")
                    if self.strict_llm:
                        raise LLMRequestError(
                            f"counterfactual audit failed: {e}"
                        ) from e
            if verdict.accepted:
                break

            requests = self._request_evidence(bb, top_n)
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
                    bb.tacg = build_tacg_from_incident(inc)
                    try:
                        run_perception(
                            bb,
                            inc,
                            llm_backend=self.llm_backend,
                            strict_llm=self.strict_llm,
                        )
                    except Exception as e:
                        bb.log("EVIDENCE", "coordinator",
                               f"Perception skipped: {e}")
                        if self.strict_llm:
                            raise LLMRequestError(
                                f"perception/fusion failed: {e}"
                            ) from e
                        raise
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
            self._request_evidence(bb, top_n)

        # LLM-driven debate transcript (grounded view of the EWAC decision)
        if self.enable_debate:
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
        else:
            bb.log("GROUNDED_ARBITRATION", "debate_moderator",
                   "Debate transcript skipped by runtime profile")

        # (A) ACTION + (R) REMEDIATION --------------------------------------
        if verdict and verdict.chosen_hypothesis_id and verdict.accepted:
            h = bb.hypotheses[verdict.chosen_hypothesis_id]
            if self.enable_action_llm:
                plan = LLMRemediationPlannerAgent(
                    self.kb,
                    self.llm_backend,
                ).plan(bb, h)
                if plan is None:
                    plan = LLMProvisionalSOPDraftAgent(
                        self.kb,
                        self.llm_backend,
                    ).draft(bb, h)
            else:
                plan = None
            if plan is None:
                plan = RemediationPlannerAgent(self.kb).plan(bb, h)
            if plan:
                affected = bb.tacg.topology.downstream(h.root_node)
                RiskSafetyAgent().assess(bb, plan, blast_radius=len(affected),
                                         auto_approve=self.auto_approve)
                if self.enable_action_llm:
                    LLMRiskReviewerAgent(self.llm_backend).review(
                        bb,
                        h,
                        plan,
                        blast_radius=len(affected),
                        auto_approve=self.auto_approve,
                    )
                ProcedureFlowAgent(self.kb).compile(bb, h, plan)
                ToolExecutionAgent(
                    self.llm_backend if self.enable_action_llm else None
                ).execute(bb, h, inc, plan)
                ValidationAgent().validate(bb, h, inc, auto_approve=self.auto_approve)
        else:
            bb.log("ACTION", "coordinator",
                   "No accepted root cause; escalating ranked shortlist to human.")

        # Human-facing NOC handoff. This LLM call summarizes already grounded
        # EDGAR artifacts, including execution/validation state; it does not
        # override RCA or remediation safety gates.
        if self.enable_operator_brief:
            try:
                from telco_marco.agents.llm_ops import LLMIncidentBriefAgent
                LLMIncidentBriefAgent(self.llm_backend).generate(
                    bb, raise_on_error=self.strict_llm
                )
            except Exception as e:
                bb.log("ACTION", "llm_incident_brief",
                       f"Operator brief skipped: {e}")
                if self.strict_llm:
                    raise LLMRequestError(
                        f"operator brief generation failed: {e}"
                    ) from e
        else:
            bb.log("ACTION", "llm_incident_brief",
                   "Operator brief skipped by runtime profile")

        from telco_marco.core.llm_audit import build_llm_usage_audit
        from telco_marco.core.sota_alignment import build_sota_alignment_card
        build_llm_usage_audit(bb, backend=self.llm_backend)
        build_sota_alignment_card(bb)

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
