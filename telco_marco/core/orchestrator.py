"""EDGAR orchestrator: evidence -> diagnosis -> grounded arbitration -> handoff.

This is the state machine that drives the TELCO-MARCO multi-agent loop over the
shared blackboard.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from telco_marco.agents.consensus import EWACConfig, JudgeAgent
from telco_marco.agents.diagnostic_tools import DiagnosticToolAgent
from telco_marco.agents.perception import run_perception
from telco_marco.agents.reasoning import (DefenderAgent, ProsecutorAgent,
                                         VerifierAgent)
from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import Verdict
from telco_marco.core.tacg import build_tacg_from_incident
from telco_marco.data.adapters import ActiveTelemetryProvider
from telco_marco.data.generator import Incident
from telco_marco.data.knowledge import KnowledgeBase
from telco_marco.diagnostic_triage import (
    DiagnosticTriagePolicy,
    DiagnosticTriagePolicyError,
    apply_diagnostic_triage,
    load_diagnostic_triage_policy,
)
from telco_marco.llm.backend import (LLMBackend, LLMConfigurationError,
                                     LLMRequestError)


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
                 llm_backend: Optional[LLMBackend] = None,
                 strict_llm: bool = False,
                 llm_samples: int = 1,
                 evidence_provider: Optional[ActiveTelemetryProvider] = None,
                 enable_debate: bool = True,
                 enable_llm_evidence_planner: bool = True,
                 enable_sop_reranker: bool = False,
                 diagnostic_triage_policy=None):
        if llm_backend is None:
            raise LLMConfigurationError(
                "EDGAROrchestrator requires a real LLM backend."
            )
        self.kb = kb or KnowledgeBase()
        self.ewac = ewac or EWACConfig()
        self.max_iterations = max_iterations
        self.llm_backend = llm_backend
        self.strict_llm = bool(strict_llm)
        self.llm_samples = max(1, min(7, int(llm_samples or 1)))
        self.evidence_provider = evidence_provider
        self.enable_debate = enable_debate
        self.enable_llm_evidence_planner = enable_llm_evidence_planner
        self.enable_sop_reranker = bool(enable_sop_reranker)
        self.triage_policy_error = ""
        try:
            self.diagnostic_triage_policy = load_diagnostic_triage_policy(
                diagnostic_triage_policy
            )
        except DiagnosticTriagePolicyError as exc:
            self.diagnostic_triage_policy = DiagnosticTriagePolicy(
                threshold=1.0,
                feasible=False,
                policy_id="diagnostic-triage-invalid-fail-closed",
            )
            self.triage_policy_error = str(exc)

    @staticmethod
    def _telemetry_fingerprint(inc: Incident):
        return (
            tuple((a.id, a.ne_id, a.alarm_type, a.severity, a.t)
                  for a in inc.alarms),
            tuple((k.ne_id, k.kpi, k.value, k.t) for k in inc.kpis),
            tuple((l.ne_id, l.template, l.severity, l.t) for l in inc.logs),
        )

    def _request_evidence(self, bb: Blackboard, top_k: int):
        if not self.enable_llm_evidence_planner:
            raise LLMRequestError("LLM evidence planner is disabled")
        try:
            from telco_marco.agents.llm_reasoning import LLMEvidencePlannerAgent
            added = LLMEvidencePlannerAgent(self.llm_backend).request(
                bb,
                raise_on_error=True,
                top_k=top_k,
            )
        except Exception as e:
            bb.log("EVIDENCE", "llm_evidence_planner",
                   f"LLM evidence planning failed: {e}")
            raise LLMRequestError(
                f"evidence planning failed: {e}"
            ) from e
        if added == 0:
            raise LLMRequestError("evidence planning produced no valid requests")
        return bb.information_requests

    def _recommend_sops(self, bb: Blackboard) -> None:
        if bb.triage_status != "conclusive_triage" or not bb.verdict:
            return
        chosen = bb.hypotheses.get(bb.verdict.chosen_hypothesis_id or "")
        if chosen is None:
            return
        summaries = [
            bb.evidence[ref].summary for ref in chosen.evidence_refs
            if ref in bb.evidence
        ]
        query = " ".join(
            [chosen.root_node, chosen.fault_class, *summaries]
        )
        hits = self.kb.search_sops(
            query,
            fault_class=chosen.fault_class,
            k=8 if self.enable_sop_reranker else 3,
        )
        self.kb.attach_last_audit(bb, "sop_recommendation")
        if self.enable_sop_reranker and len(hits) > 1:
            try:
                allowed = [hit.document.id for hit in hits]
                raw = self.llm_backend.complete(
                    "You are a bounded SOP relevance reranker. Return JSON "
                    "with ordered_ids containing only supplied SOP IDs.",
                    json.dumps({
                        "diagnosis": {
                            "root": chosen.root_node,
                            "fault_class": chosen.fault_class,
                            "evidence": summaries[:12],
                        },
                        "sop_ids": allowed,
                    }),
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                parsed = json.loads(raw)
                ordered = parsed.get("ordered_ids", [])
                if not isinstance(ordered, list):
                    raise ValueError("ordered_ids must be a list")
                ordered = [item for item in ordered if item in allowed]
                if not ordered:
                    raise ValueError("reranker returned no valid SOP IDs")
                by_id = {hit.document.id: hit for hit in hits}
                hits = [by_id[item] for item in ordered]
                hits.extend(by_id[item] for item in allowed if item not in ordered)
                if bb.knowledge_retrieval_audits:
                    audit = bb.knowledge_retrieval_audits[-1]
                    audit.reranked = True
                    audit.reranker_reason = "validated bounded SOP rerank"
            except Exception as exc:
                if bb.knowledge_retrieval_audits:
                    audit = bb.knowledge_retrieval_audits[-1]
                    audit.reranked = False
                    audit.reranker_reason = f"deterministic order retained: {exc}"
                bb.log(
                    "HANDOFF", "sop_reranker",
                    f"SOP reranker fallback: {exc}",
                )
        bb.sop_recommendations = [
            {
                "sop_id": hit.document.id,
                "title": self._handoff_wording(hit.document.title),
                "version": hit.document.version,
                "score": hit.score,
                "preconditions": [
                    self._handoff_wording(item)
                    for item in hit.document.preconditions
                ],
                "recommended_steps": [
                    self._handoff_wording(step[0])
                    for step in hit.document.steps
                ],
            }
            for hit in hits[:1]
        ]
        bb.log(
            "HANDOFF", "sop_recommendation",
            f"Retrieved {len(bb.sop_recommendations)} approved SOP recommendations",
        )

    @staticmethod
    def _handoff_wording(value: str) -> str:
        """Keep operator copy free of network-control state claims."""
        text = str(value)
        substitutions = (
            (r"\broll" r"back\b", "restore previous state"),
            (r"\bexecut(?:e|ed|es|ing|ion)\b", "perform"),
            (r"\bremediation\b", "operator response"),
            (r"\bvalidat(?:e|ed|es|ing|ion)\b", "confirm"),
        )
        for pattern, replacement in substitutions:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def _finish(
        self,
        bb: Blackboard,
        verdict: Optional[Verdict],
        inc: Incident,
    ) -> OrchestratorResult:
        for request in bb.information_requests:
            if request.status == "pending":
                request.status = "unavailable"
        chosen = (
            bb.hypotheses.get(verdict.chosen_hypothesis_id or "")
            if verdict else None
        )
        roots = (
            [item.root_node for item in bb.root_cause_set.components]
            if bb.root_cause_set and bb.root_cause_set.components
            else [chosen.root_node] if chosen else []
        )
        triage_prediction = {
            "root": chosen.root_node if chosen else "",
            "roots": roots,
            "confidence": verdict.confidence if verdict else 0.0,
            "accepted": bool(verdict and verdict.accepted),
            "root_set_decomposed": bool(
                bb.root_cause_set and len(bb.root_cause_set.components) >= 2
            ),
            "ranking": [{
                "verified": chosen.verified,
                "uncertainty": chosen.uncertainty,
                "profile_based": bool(
                    chosen.verification_details.get("profile_based", False)
                ),
            }] if chosen else [],
        }
        apply_diagnostic_triage(
            triage_prediction,
            self.diagnostic_triage_policy,
        )
        bb.triage_status = triage_prediction["triage_status"]
        bb.triage_details = {
            "confidence": verdict.confidence if verdict else 0.0,
            "margin": verdict.margin if verdict else 0.0,
            "reason": triage_prediction["diagnostic_triage_reason"],
            "threshold": triage_prediction.get("diagnostic_triage_threshold"),
            "policy_id": triage_prediction.get(
                "diagnostic_triage_policy_id", "legacy_ewac"
            ),
            "policy_error": self.triage_policy_error,
        }
        self._recommend_sops(bb)
        from telco_marco.agents.llm_ops import LLMIncidentBriefAgent
        LLMIncidentBriefAgent(self.llm_backend).generate(bb, raise_on_error=False)

        from telco_marco.core.llm_audit import build_llm_usage_audit
        from telco_marco.core.sota_alignment import build_sota_alignment_card
        build_llm_usage_audit(bb, backend=self.llm_backend)
        build_sota_alignment_card(bb)

        correct_root = correct_fc = False
        if verdict and verdict.chosen_hypothesis_id:
            hypothesis = bb.hypotheses[verdict.chosen_hypothesis_id]
            truth_roots = set(inc.ground_truth_roots or [inc.ground_truth_root])
            correct_root = hypothesis.root_node in truth_roots
            truth_fault_classes = set(
                inc.meta.get("concurrent_fault_classes", [])
            )
            if not truth_fault_classes and inc.ground_truth_fault_class:
                truth_fault_classes = {inc.ground_truth_fault_class}
            correct_fc = hypothesis.fault_class in truth_fault_classes
        return OrchestratorResult(bb, verdict, correct_root, correct_fc)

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

        # Evidence-or-abstain short-circuit. If perception found no observable
        # telemetry to ground a hypothesis (e.g. an incident whose root alarms,
        # logs and KPIs were all dropped), there is nothing for the LLM stages
        # to reason over. Per the evidence-or-abstain contract this is a safe
        # abstention, not an LLM failure, so we skip diagnosis and emit a
        # no-evidence verdict instead of crashing the LLM hypothesis stage.
        if not bb.observation_profile or not bb.observation_profile.nodes:
            verdict = Verdict(
                chosen_hypothesis_id=None,
                confidence=0.0,
                margin=0.0,
                accepted=False,
                reason=(
                    "abstain: no observable evidence to ground a hypothesis; "
                    "request root telemetry before operator handoff"
                ),
                ranking=[],
            )
            bb.verdict = verdict
            bb.log(
                "DIAGNOSIS",
                "coordinator",
                "No observable evidence; abstaining and requesting telemetry "
                "without invoking LLM diagnosis.",
            )
            try:
                requests = self._request_evidence(bb, top_k=3)
            except LLMRequestError as e:
                bb.log("EVIDENCE", "coordinator",
                       f"No telemetry request could be planned: {e}")
                requests = []
            if self.evidence_provider is not None and self.max_iterations > 1:
                before = self._telemetry_fingerprint(inc)
                acquisition = self.evidence_provider.acquire(inc, requests)
                fulfilled = set(acquisition.fulfilled_request_ids)
                for request in bb.information_requests:
                    if request.id in fulfilled:
                        request.status = "fulfilled"
                if self._telemetry_fingerprint(acquisition.incident) != before:
                    inc = acquisition.incident
                    bb.tacg = build_tacg_from_incident(inc)
                    run_perception(
                        bb,
                        inc,
                        llm_backend=self.llm_backend,
                        strict_llm=self.strict_llm,
                    )
                    bb.log(
                        "EVIDENCE", "coordinator",
                        "Active telemetry acquisition recovered observations; "
                        "entering diagnosis",
                        fulfilled_requests=len(fulfilled),
                    )
            if not bb.observation_profile or not bb.observation_profile.nodes:
                return self._finish(bb, verdict, inc)

        verdict = None
        top_n = 3
        for it in range(1, self.max_iterations + 1):
            bb.iteration = it
            # reset hypotheses each iteration (re-diagnosis)
            bb.hypotheses.clear()

            # (D) DIAGNOSIS --------------------------------------------------
            DiagnosticToolAgent(self.kb).run(bb, top_k=max(8, top_n + 3))
            # LLM-first hypothesis generation. Deterministic code may validate
            # and score hypotheses, but it no longer synthesizes replacements.
            try:
                from telco_marco.agents.llm_reasoning import LLMHypothesisAgent
                llm_added = LLMHypothesisAgent(self.llm_backend).suggest(
                    bb,
                    raise_on_error=True,
                    max_suggestions=max(top_n, 5),
                    primary=True,
                    samples=self.llm_samples,
                )
            except Exception as e:
                bb.log("DIAGNOSIS", "llm_hypothesis_agent",
                       f"LLM hypothesis suggestion failed: {e}")
                raise LLMRequestError(
                    f"hypothesis generation failed: {e}"
                ) from e
            if llm_added == 0:
                raise LLMRequestError(
                    "hypothesis generation produced no valid grounded candidates"
                )
            bb.log(
                "DIAGNOSIS",
                "coordinator",
                f"LLM-first diagnosis produced {llm_added} valid hypotheses",
            )

            # (G) GROUNDED ARBITRATION ---------------------------------------
            pros, defn = ProsecutorAgent(), DefenderAgent()
            ver = VerifierAgent(self.llm_backend, strict=self.strict_llm)
            for h in list(bb.hypotheses.values()):
                pros.argue(bb, h)
                defn.argue(bb, h)
                ver.verify(bb, h, inc)
            try:
                from telco_marco.agents.llm_reasoning import LLMStructuredCriticAgent
                LLMStructuredCriticAgent(self.llm_backend).critique(
                    bb,
                    raise_on_error=True,
                    top_k=top_n,
                )
            except Exception as e:
                bb.log("GROUNDED_ARBITRATION", "llm_structured_critic",
                       f"LLM structured critique failed: {e}")
                raise LLMRequestError(
                    f"structured critique failed: {e}"
                ) from e
            try:
                from telco_marco.agents.llm_reasoning import LLMArbitrationAdvisorAgent
                LLMArbitrationAdvisorAgent(self.llm_backend).advise(
                    bb,
                    raise_on_error=True,
                    top_k=top_n,
                )
            except Exception as e:
                bb.log("GROUNDED_ARBITRATION", "llm_arbitration_advisor",
                       f"LLM arbitration advice failed: {e}")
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
                        raise_on_error=True,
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
                           f"LLM counterfactual audit failed: {e}")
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

            bb.log("DIAGNOSIS", "coordinator",
                   f"Iteration {it} inconclusive; widening to top_n={top_n}")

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
                       f"Debate transcript failed: {e}")
                raise LLMRequestError(
                    f"debate generation failed: {e}"
                ) from e
        else:
            bb.log("GROUNDED_ARBITRATION", "debate_moderator",
                   "Debate transcript skipped by runtime profile")

        bb.log(
            "HANDOFF", "coordinator",
            "Diagnosis complete; preparing NOC handoff without network actions.",
            triage_status=(
                "conclusive_triage"
                if verdict and verdict.accepted else "inconclusive"
            ),
        )
        return self._finish(bb, verdict, inc)
