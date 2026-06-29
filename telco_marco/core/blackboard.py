"""Shared blackboard + memory for TELCO-MARCO.

Agents read/write typed artifacts here. Everything is logged for an auditable
trace (the EDGAR loop reads/writes through this object).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from telco_marco.core.schemas import (ActionPlan, AgentChainAudit, Argument,
                                      ConsensusRobustnessAudit,
                                      DiagnosticToolAudit,
                                      Evidence, ExecutionTrace, Hypothesis,
                                      InformationRequest, LLMArbitrationAdvice,
                                      LLMCounterfactualAudit,
                                      LLMObservationInterpretation,
                                      LLMRiskReview,
                                      LLMSelfConsistencyVote,
                                      LLMUsageAudit,
                                      ProcedureFlow, RootCauseSet,
                                      SOTAAlignmentCard,
                                      TimeAlignedObservationProfile,
                                      ValidationResult, Verdict)
from telco_marco.core.tacg import TACG


@dataclass
class TraceEvent:
    phase: str
    agent: str
    message: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Blackboard:
    incident_id: str = ""
    tacg: Optional[TACG] = None
    evidence: Dict[str, Evidence] = field(default_factory=dict)
    hypotheses: Dict[str, Hypothesis] = field(default_factory=dict)
    arguments: List[Argument] = field(default_factory=list)
    verdict: Optional[Verdict] = None
    agent_chain_audit: Optional[AgentChainAudit] = None
    consensus_robustness_audit: Optional[ConsensusRobustnessAudit] = None
    llm_arbitration_advice: Optional[LLMArbitrationAdvice] = None
    llm_counterfactual_audit: Optional[LLMCounterfactualAudit] = None
    llm_self_consistency: Optional[LLMSelfConsistencyVote] = None
    llm_observation_interpretation: Optional[LLMObservationInterpretation] = None
    llm_usage_audit: Optional[LLMUsageAudit] = None
    sota_alignment_card: Optional[SOTAAlignmentCard] = None
    observation_profile: Optional[TimeAlignedObservationProfile] = None
    diagnostic_tool_audit: Optional[DiagnosticToolAudit] = None
    root_cause_set: Optional[RootCauseSet] = None
    plan: Optional[ActionPlan] = None
    procedure_flow: Optional[ProcedureFlow] = None
    execution_trace: Optional[ExecutionTrace] = None
    llm_risk_review: Optional[LLMRiskReview] = None
    validation: Optional[ValidationResult] = None
    debate_transcript: Optional[str] = None
    operator_brief: Optional[str] = None
    information_requests: List[InformationRequest] = field(default_factory=list)
    trace: List[TraceEvent] = field(default_factory=list)
    iteration: int = 0

    # --- writers ---
    def add_evidence(self, ev: Evidence) -> str:
        for existing in self.evidence.values():
            if (
                existing.kind == ev.kind
                and existing.source_agent == ev.source_agent
                and existing.node_ref == ev.node_ref
                and existing.payload == ev.payload
            ):
                return existing.id
        self.evidence[ev.id] = ev
        return ev.id

    def add_hypothesis(self, h: Hypothesis) -> str:
        self.hypotheses[h.id] = h
        return h.id

    def add_argument(self, a: Argument) -> None:
        self.arguments.append(a)

    def add_information_request(self, request: InformationRequest) -> str:
        for existing in self.information_requests:
            if existing.node_ref == request.node_ref:
                existing.evidence_kinds = sorted(
                    set(existing.evidence_kinds) | set(request.evidence_kinds),
                    key=lambda kind: kind.value,
                )
                existing.expected_information_gain = max(
                    existing.expected_information_gain,
                    request.expected_information_gain,
                )
                existing.priority = min(existing.priority, request.priority)
                if request.rationale not in existing.rationale:
                    existing.rationale += " " + request.rationale
                return existing.id
        self.information_requests.append(request)
        return request.id

    def log(self, phase: str, agent: str, message: str, **data) -> None:
        self.trace.append(TraceEvent(phase, agent, message, data))

    # --- readers ---
    def evidence_for(self, refs: List[str]) -> List[Evidence]:
        return [self.evidence[r] for r in refs if r in self.evidence]

    def ranked_hypotheses(self) -> List[Hypothesis]:
        return sorted(self.hypotheses.values(), key=lambda h: h.confidence, reverse=True)
