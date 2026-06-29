"""Typed artifacts exchanged on the TELCO-MARCO blackboard.

Every artifact carries provenance, evidence references, and confidence so the
whole troubleshooting trace is auditable and reproducible.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


def _uid(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


class Domain(str, Enum):
    RAN = "RAN"
    TRANSPORT = "TRANSPORT"
    CORE = "CORE"
    SERVICE = "SERVICE"
    UNKNOWN = "UNKNOWN"


class EvidenceKind(str, Enum):
    ALARM = "alarm"
    KPI = "kpi"
    LOG = "log"
    TOPOLOGY = "topology"
    SOP = "sop"
    TICKET = "ticket"


# Strength of an evidence item: verified > retrieved > asserted.
EVIDENCE_STRENGTH = {"verified": 1.0, "retrieved": 0.6, "asserted": 0.2}


@dataclass
class Evidence:
    kind: EvidenceKind
    summary: str
    source_agent: str
    payload: Dict[str, Any] = field(default_factory=dict)
    node_ref: Optional[str] = None          # TACG node this evidence anchors to
    domain: Domain = Domain.UNKNOWN
    strength: str = "retrieved"             # asserted | retrieved | verified
    timestamp: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: _uid("ev"))

    @property
    def strength_score(self) -> float:
        return EVIDENCE_STRENGTH.get(self.strength, 0.2)


@dataclass
class Hypothesis:
    """A candidate root cause, grounded in evidence and falsifiable."""
    root_node: str                          # TACG node id believed to be root cause
    fault_class: str                        # e.g. "transport_link_failure"
    statement: str
    source_agent: str
    evidence_refs: List[str] = field(default_factory=list)
    falsification_test: str = ""            # how to try to disprove it
    domains_supporting: List[Domain] = field(default_factory=list)
    confidence: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)  # EWAC sub-scores
    rebuttals: List[str] = field(default_factory=list)
    verified: Optional[bool] = None
    uncertainty: float = 1.0                 # 0=certain, 1=insufficient/ambiguous
    verification_details: Dict[str, Any] = field(default_factory=dict)
    missing_evidence: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: _uid("hyp"))


@dataclass
class Argument:
    hypothesis_id: str
    stance: str                             # "prosecute" | "defend"
    text: str
    source_agent: str
    evidence_refs: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: _uid("arg"))


@dataclass
class Verdict:
    chosen_hypothesis_id: Optional[str]
    confidence: float
    margin: float
    accepted: bool
    reason: str
    ranking: List[Dict[str, Any]] = field(default_factory=list)
    id: str = field(default_factory=lambda: _uid("vrd"))


@dataclass
class AgentVote:
    """One mABC-style agent-chain vote over the current top hypothesis."""
    agent: str
    vote: str                                # for | against | abstain
    weight: float
    rationale: str
    evidence_refs: List[str] = field(default_factory=list)


@dataclass
class AgentChainAudit:
    """Weighted consensus certificate, separate from the EWAC score itself.

    This is inspired by blockchain-style multi-agent voting, but grounded in
    TELCO-MARCO's existing artifacts: each vote is computed from evidence,
    topology, verification and rebuttal components already on the blackboard.
    """
    hypothesis_id: str
    root_node: str
    fault_class: str
    support_rate: float
    participation_rate: float
    passed: bool
    threshold: float
    min_participation: float
    votes: List[AgentVote] = field(default_factory=list)
    id: str = field(default_factory=lambda: _uid("aca"))


@dataclass
class ConsensusPerturbation:
    """One single-agent robustness perturbation over the consensus vote."""
    mode: str                                # drop | flip
    agent: str
    support_rate: float
    participation_rate: float
    passed: bool


@dataclass
class ConsensusRobustnessAudit:
    """mABC-facing robustness check over the weighted agent-chain vote.

    It asks whether the consensus certificate remains above threshold if one
    specialist disappears (`drop`) or behaves adversarially (`flip`). This is an
    audit artifact only; EWAC/GVL still decide the verdict.
    """
    hypothesis_id: str
    stable_under_single_drop: bool
    stable_under_single_flip: bool
    worst_support_rate: float
    worst_participation_rate: float
    support_threshold: float
    min_participation: float
    perturbations: List[ConsensusPerturbation] = field(default_factory=list)
    source_agent: str = "consensus_robustness_auditor"
    id: str = field(default_factory=lambda: _uid("cra"))


@dataclass
class LLMArbitrationRank:
    """One validated LLM arbitration opinion over a hypothesis."""
    hypothesis_id: str
    rank: int
    confidence: float
    rationale: str
    evidence_refs: List[str] = field(default_factory=list)
    risk_notes: List[str] = field(default_factory=list)


@dataclass
class LLMArbitrationAdvice:
    """Structured LLM consensus-side advice, bounded by EWAC/GVL gates."""
    rankings: List[LLMArbitrationRank] = field(default_factory=list)
    source_agent: str = "llm_arbitration_advisor"
    id: str = field(default_factory=lambda: _uid("lad"))


@dataclass
class LLMCounterfactualCheck:
    """One validated LLM stress-test against an accepted/leading RCA."""
    hypothesis_id: str
    status: str                              # passed | warning | contradicted | needs_evidence
    claim: str
    rationale: str
    evidence_refs: List[str] = field(default_factory=list)
    uncertainty_delta: float = 0.0
    information_request_ids: List[str] = field(default_factory=list)


@dataclass
class LLMCounterfactualAudit:
    """Tightening-only counterfactual audit before remediation.

    The LLM may identify contradictions or missing observations, but it cannot
    reduce uncertainty, raise confidence, accept a verdict, or authorize action.
    """
    verdict_id: Optional[str]
    checks: List[LLMCounterfactualCheck] = field(default_factory=list)
    overall_risk: float = 0.0
    robustness_score: float = 1.0
    summary: str = ""
    source_agent: str = "llm_counterfactual_auditor"
    id: str = field(default_factory=lambda: _uid("lca"))


@dataclass
class LLMSelfConsistencyBranch:
    """Aggregated root/fault branch from multiple validated LLM samples."""
    root_node: str
    fault_class: str
    vote_count: int
    sample_support_rate: float
    mean_confidence: float
    evidence_refs: List[str] = field(default_factory=list)
    rationales: List[str] = field(default_factory=list)


@dataclass
class LLMSelfConsistencyVote:
    """Validated self-consistency vote over LLM-generated diagnoses.

    This artifact is intentionally advisory: it can add a small EWAC component,
    but it cannot bypass root/evidence validation, GVL, EWAC gates or HITL.
    """
    samples_requested: int
    samples_valid: int
    branches: List[LLMSelfConsistencyBranch] = field(default_factory=list)
    source_agent: str = "llm_self_consistency"
    id: str = field(default_factory=lambda: _uid("lsc"))


@dataclass
class LLMUsageItem:
    """Runtime audit row for one LLM-capable agent/call site."""
    agent: str
    role: str
    status: str                              # active | fallback | not_applicable
    artifact: str = ""
    guardrail: str = ""
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    gvl_submitted: int = 0
    gvl_rejected: int = 0
    guardrail_rejected: int = 0


@dataclass
class LLMUsageAudit:
    """Summary of LLM-first usage and fallback/guardrail behavior."""
    items: List[LLMUsageItem] = field(default_factory=list)
    active_count: int = 0
    fallback_count: int = 0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    gvl_submitted: int = 0
    gvl_rejected: int = 0
    guardrail_rejected: int = 0
    source_agent: str = "llm_usage_auditor"
    id: str = field(default_factory=lambda: _uid("lua"))


@dataclass
class SOTAAlignmentItem:
    """Runtime evidence for one SOTA-facing design direction."""
    direction: str
    status: str                              # present | partial | missing
    mechanism: str
    evidence: List[str] = field(default_factory=list)
    caveat: str = ""


@dataclass
class SOTAAlignmentCard:
    """Per-incident scorecard mapping TELCO-MARCO artifacts to SOTA themes."""
    items: List[SOTAAlignmentItem] = field(default_factory=list)
    readiness_score: float = 0.0
    source_agent: str = "sota_alignment_auditor"
    id: str = field(default_factory=lambda: _uid("sota"))


@dataclass
class ObservationNodeProfile:
    """Time-aligned multimodal observation summary for one network element."""
    node_ref: str
    first_seen: int
    last_seen: int
    modality_counts: Dict[str, int] = field(default_factory=dict)
    evidence_refs: List[str] = field(default_factory=list)
    dominant_metric_family: str = ""
    profile_strength: float = 0.0
    downstream_support: float = 0.0
    fused_score: float = 0.0
    role_hint: str = "candidate"             # candidate | symptom | context


@dataclass
class TimeAlignedObservationProfile:
    """Tool-produced multimodal snapshot inspired by TAMO-style perception."""
    nodes: List[ObservationNodeProfile] = field(default_factory=list)
    source_agent: str = "observation_fusion"
    modality_set: List[str] = field(default_factory=list)
    time_span: Optional[List[int]] = None
    id: str = field(default_factory=lambda: _uid("obs"))


@dataclass
class LLMObservationCandidate:
    """One validated LLM interpretation over the fused observation profile."""
    node_ref: str
    role_hint: str                           # candidate | symptom | context
    confidence: float
    rationale: str
    evidence_refs: List[str] = field(default_factory=list)
    risk_notes: List[str] = field(default_factory=list)


@dataclass
class LLMObservationInterpretation:
    """LLM-first perception/fusion artifact bounded to known nodes/evidence."""
    candidates: List[LLMObservationCandidate] = field(default_factory=list)
    narrative: str = ""
    source_agent: str = "llm_observation_fusion"
    id: str = field(default_factory=lambda: _uid("loi"))


@dataclass
class DiagnosticToolCandidate:
    """Tool-produced root/fault/SOP candidate for LLM/tool-assisted RCA."""
    node_ref: str
    root_score: float
    fault_class: str
    fault_score: float
    sop_ref: Optional[str] = None
    sop_score: float = 0.0
    causal_coverage: float = 0.0
    specificity: float = 0.0
    counterfactual_support: float = 0.0
    evidence_refs: List[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class DiagnosticToolAudit:
    """TAMO-style deterministic tool outputs exposed to LLM agents.

    This is not a verdict. It is a compact, auditable workbench over existing
    blackboard evidence: root localization, fault typing, SOP matching and
    propagation/counterfactual support.
    """
    candidates: List[DiagnosticToolCandidate] = field(default_factory=list)
    tool_names: List[str] = field(default_factory=list)
    source_agent: str = "diagnostic_tool_agent"
    id: str = field(default_factory=lambda: _uid("dta"))


@dataclass
class InformationRequest:
    """A concrete next observation needed to reduce diagnostic uncertainty."""
    node_ref: str
    evidence_kinds: List[EvidenceKind]
    rationale: str
    expected_information_gain: float = 0.0
    priority: int = 1
    status: str = "pending"                 # pending | fulfilled | unavailable
    hypothesis_id: Optional[str] = None
    id: str = field(default_factory=lambda: _uid("req"))


@dataclass
class RootCauseComponent:
    """One independently verified branch of a concurrent-fault incident."""
    hypothesis_id: str
    root_node: str
    fault_class: str
    confidence: float
    uncertainty: float
    evidence_refs: List[str] = field(default_factory=list)
    affected_nodes: List[str] = field(default_factory=list)


@dataclass
class RootCauseSet:
    """Structured decomposition when a single-root verdict would be incomplete."""
    components: List[RootCauseComponent] = field(default_factory=list)
    status: str = "suspected"               # suspected | confirmed | resolved
    rationale: str = ""
    id: str = field(default_factory=lambda: _uid("rcs"))


@dataclass
class ActionStep:
    description: str
    sop_ref: Optional[str] = None
    risk: float = 0.0                       # 0..1
    rollback: Optional[str] = None
    requires_approval: bool = False
    approval_state: str = "auto"            # auto | pending | approved | rejected
    executed: bool = False


@dataclass
class ProcedureStep:
    """One constrained step in the SOP-derived incident handling flow."""
    stage: str                                # observe | diagnose | remediate | validate
    description: str
    satisfied: bool
    evidence_refs: List[str] = field(default_factory=list)
    action_step_index: Optional[int] = None
    sop_ref: Optional[str] = None
    blockers: List[str] = field(default_factory=list)


@dataclass
class ProcedureFlow:
    """SOP/Flow-of-Action contract for safe troubleshooting execution."""
    root_cause_hypothesis_id: str
    sop_ref: Optional[str]
    steps: List[ProcedureStep] = field(default_factory=list)
    precondition_coverage: float = 0.0
    executable: bool = False
    blockers: List[str] = field(default_factory=list)
    source_agent: str = "procedure_flow"
    id: str = field(default_factory=lambda: _uid("flow"))


@dataclass
class ExecutionStepResult:
    """Auditable result of one sandboxed SOP/tool execution step."""
    action_step_index: int
    description: str
    tool: str
    status: str                              # executed | blocked | skipped
    output: str
    rollback_ref: Optional[str] = None
    evidence_refs: List[str] = field(default_factory=list)


@dataclass
class ExecutionTrace:
    """Sandboxed execution certificate for NOC remediation actions.

    The trace is intentionally separate from ValidationResult: execution says
    what action/tool steps were allowed and run; validation says whether the
    observable incident state is expected to recover after those steps.
    """
    plan_id: str
    procedure_flow_id: Optional[str]
    status: str                              # executed | blocked | skipped
    results: List[ExecutionStepResult] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)
    source_agent: str = "tool_execution"
    id: str = field(default_factory=lambda: _uid("exec"))


@dataclass
class ActionPlan:
    root_cause_hypothesis_id: str
    steps: List[ActionStep] = field(default_factory=list)
    source_agent: str = "remediation_planner"
    overall_risk: float = 0.0
    procedure_flow_id: Optional[str] = None
    execution_allowed: bool = True
    provisional: bool = False
    provisional_reason: str = ""
    blockers: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: _uid("plan"))


@dataclass
class LLMRiskFinding:
    """One validated LLM safety finding for a remediation step."""
    action_step_index: int
    severity: str                            # low | medium | high
    risk_delta: float
    requires_human_approval: bool
    rationale: str
    rollback_gap: str = ""


@dataclass
class LLMRiskReview:
    """LLM risk/safety review that can only tighten execution gates."""
    plan_id: str
    findings: List[LLMRiskFinding] = field(default_factory=list)
    overall_decision: str = "allow"          # allow | hold_for_human | block
    summary: str = ""
    source_agent: str = "llm_risk_reviewer"
    id: str = field(default_factory=lambda: _uid("lrr"))


@dataclass
class ValidationResult:
    success: bool
    recovered_kpis: List[str] = field(default_factory=list)
    cleared_alarms: List[str] = field(default_factory=list)
    note: str = ""
