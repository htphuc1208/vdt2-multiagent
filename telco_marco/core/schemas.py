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
class ActionPlan:
    root_cause_hypothesis_id: str
    steps: List[ActionStep] = field(default_factory=list)
    source_agent: str = "remediation_planner"
    overall_risk: float = 0.0
    id: str = field(default_factory=lambda: _uid("plan"))


@dataclass
class ValidationResult:
    success: bool
    recovered_kpis: List[str] = field(default_factory=list)
    cleared_alarms: List[str] = field(default_factory=list)
    note: str = ""
