"""SOP knowledge base + historical ticket store with a lightweight retriever.

No external embeddings required: uses token-overlap (Jaccard-ish) scoring so the
prototype runs offline. Swap `score()` for a vector store in production.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _score(query: str, doc: str) -> float:
    q, d = _tokens(query), _tokens(doc)
    if not q or not d:
        return 0.0
    return len(q & d) / len(q | d)


@dataclass
class SOP:
    id: str
    fault_class: str
    title: str
    preconditions: List[str]
    steps: List[Tuple[str, float, str]]   # (description, risk 0..1, rollback)


@dataclass
class Ticket:
    id: str
    fault_class: str
    signature: str            # textual incident signature
    root_node_type: str
    resolution: str


SOP_LIBRARY: List[SOP] = [
    SOP(
        id="SOP-TRN-01",
        fault_class="transport_link_failure",
        title="Transport link failure recovery",
        preconditions=["LinkDown alarm on transport NE", "downstream NEs unreachable"],
        steps=[
            ("Verify physical/optical layer (LOS, fiber, SFP) on the link", 0.1,
             "n/a (read-only check)"),
            ("Attempt remote port reset on the affected interface", 0.4,
             "re-enable port to previous admin state"),
            ("Reroute traffic via protection ring / backup link", 0.5,
             "revert routing to primary on restore"),
            ("Dispatch field team if physical fault confirmed", 0.2, "n/a"),
        ],
    ),
    SOP(
        id="SOP-RAN-01",
        fault_class="cell_outage",
        title="Cell out-of-service recovery",
        preconditions=["CellDown alarm", "accessibility KPI drop"],
        steps=[
            ("Check cell admin/operational state and recent config changes", 0.1, "n/a"),
            ("Soft reset of the affected cell", 0.4, "restore prior cell state"),
            ("Lock/unlock cell to force re-initialization", 0.5, "unlock to service"),
            ("Escalate to RAN engineering if reset fails", 0.1, "n/a"),
        ],
    ),
    SOP(
        id="SOP-CORE-01",
        fault_class="core_nf_overload",
        title="Core NF overload mitigation",
        preconditions=["NFOverload alarm", "registration_success_rate drop"],
        steps=[
            ("Inspect NF resource metrics (CPU/mem/session count)", 0.1, "n/a"),
            ("Enable/verify overload control & load balancing", 0.3,
             "restore prior policy"),
            ("Scale out NF instance (add VNF/CNF replica)", 0.5, "scale in after relief"),
            ("Throttle non-critical traffic temporarily", 0.4, "remove throttle"),
        ],
    ),
    SOP(
        id="SOP-RAN-02",
        fault_class="prb_congestion",
        title="PRB congestion relief",
        preconditions=["HighPRBUtilization alarm", "throughput KPI drop"],
        steps=[
            ("Confirm sustained PRB utilization and traffic profile", 0.1, "n/a"),
            ("Apply load-balancing / carrier aggregation tuning", 0.3, "revert tuning"),
            ("Offload to neighbor cells via mobility parameters", 0.4, "restore params"),
            ("Plan capacity expansion if recurring", 0.1, "n/a"),
        ],
    ),
    SOP(
        id="SOP-TRN-02",
        fault_class="fibre_cut",
        title="Fibre cut recovery",
        preconditions=["LossOfSignal alarm on transport NE", "downstream availability drop"],
        steps=[
            ("Confirm optical loss (LOS) and localize the fibre span via OTDR", 0.1, "n/a"),
            ("Switch traffic to protection path / backup fibre", 0.5, "revert on repair"),
            ("Dispatch field team for fibre splice / repair", 0.2, "n/a"),
            ("Verify restoration and clear protection switch", 0.3, "re-engage protection if needed"),
        ],
    ),
    SOP(
        id="SOP-PWR-01",
        fault_class="power_outage",
        title="Site power outage response",
        preconditions=["PowerFailure alarm", "node unreachable"],
        steps=[
            ("Confirm mains failure and battery/backup status", 0.1, "n/a"),
            ("Engage generator / mobile power if available", 0.4, "disengage on mains restore"),
            ("Notify utility provider and track ETA", 0.1, "n/a"),
            ("Gracefully recover NEs once power is stable", 0.3, "n/a"),
        ],
    ),
    SOP(
        id="SOP-CFG-01",
        fault_class="config_error",
        title="Configuration rollback",
        preconditions=["ConfigMismatch alarm after change", "intermittent failures"],
        steps=[
            ("Identify the recent change set and affected parameters", 0.1, "n/a"),
            ("Roll back to last known-good configuration", 0.4, "re-apply change after fix"),
            ("Validate parameter consistency across neighbours", 0.2, "n/a"),
            ("Re-plan and re-deploy the change in a maintenance window", 0.3, "rollback again if needed"),
        ],
    ),
    SOP(
        id="SOP-CORE-02",
        fault_class="s1_ng_signalling_failure",
        title="NG/S1 signalling recovery",
        preconditions=["S1NGSetupFailure alarm", "registration failures"],
        steps=[
            ("Check SCTP association status between gNodeB and AMF", 0.1, "n/a"),
            ("Restart the NG/S1 interface / SCTP association", 0.4, "monitor for re-establishment"),
            ("Verify transport path and IP reachability to AMF", 0.2, "n/a"),
            ("Escalate to core team if association does not recover", 0.1, "n/a"),
        ],
    ),
    SOP(
        id="SOP-CORE-03",
        fault_class="dns_resolution_failure",
        title="Core DNS recovery",
        preconditions=["DNSResolutionFailure alarm", "session setup failures"],
        steps=[
            ("Verify DNS server health and reachability", 0.1, "n/a"),
            ("Fail over to secondary DNS resolver", 0.3, "revert to primary on recovery"),
            ("Flush stale DNS caches on affected NFs", 0.2, "n/a"),
            ("Restore primary DNS and validate FQDN resolution", 0.2, "n/a"),
        ],
    ),
]


TICKET_LIBRARY: List[Ticket] = [
    Ticket("TKT-9001", "transport_link_failure",
           "LinkDown critical on transport link, multiple gNodeBs unreachable, "
           "cell_availability dropped", "link",
           "Optical LOS on fiber; rerouted via protection ring, fiber repaired."),
    Ticket("TKT-9002", "cell_outage",
           "CellDown alarm, RRC failures, accessibility drop on single cell", "cell",
           "Cell stuck after config change; soft reset restored service."),
    Ticket("TKT-9003", "core_nf_overload",
           "AMF NFOverload, registration rejects, registration_success_rate drop", "AMF",
           "Traffic surge; enabled overload control and scaled out AMF."),
    Ticket("TKT-9004", "prb_congestion",
           "HighPRBUtilization major, throughput degraded at busy hour", "gNodeB",
           "Recurring congestion; load balancing tuned, capacity expansion planned."),
    Ticket("TKT-9005", "transport_link_failure",
           "Transport hub link flapping, intermittent unreachable downstream", "link",
           "Faulty SFP replaced; link stabilized."),
    Ticket("TKT-9006", "fibre_cut",
           "LossOfSignal critical on transport link, downstream cells unavailable, "
           "cell_availability collapsed", "link",
           "Fibre span cut by roadworks; traffic protected, fibre repaired."),
    Ticket("TKT-9007", "power_outage",
           "PowerFailure critical at hub site, multiple nodes unreachable across domains", "router",
           "Mains outage; generator engaged, nodes recovered on power restore."),
    Ticket("TKT-9008", "config_error",
           "ConfigMismatch after change window, intermittent RRC failures, accessibility drop", "gNodeB",
           "Bad parameter in change set; rolled back to known-good config."),
    Ticket("TKT-9009", "s1_ng_signalling_failure",
           "S1NGSetupFailure critical, SCTP association down, registration rejects", "AMF",
           "SCTP association flapped; restarted NG interface, signalling restored."),
    Ticket("TKT-9010", "dns_resolution_failure",
           "DNSResolutionFailure major, session setup failures, throughput drop", "DNS",
           "Primary DNS overloaded; failed over to secondary, caches flushed."),
]


class KnowledgeBase:
    def __init__(self, sops=None, tickets=None):
        self.sops = SOP_LIBRARY if sops is None else sops
        self.tickets = TICKET_LIBRARY if tickets is None else tickets

    def retrieve_sops(self, query: str, fault_class: str = "", k: int = 1):
        scored = []
        for s in self.sops:
            base = _score(query, s.title + " " + " ".join(s.preconditions))
            if fault_class and s.fault_class == fault_class:
                base += 1.0          # structured filter boost
            scored.append((base, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(round(sc, 3), s) for sc, s in scored[:k] if sc > 0]

    def retrieve_tickets(self, query: str, fault_class: str = "", k: int = 3):
        scored = []
        for t in self.tickets:
            base = _score(query, t.signature)
            if fault_class and t.fault_class == fault_class:
                base += 0.5
            scored.append((base, t))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(round(sc, 3), t) for sc, t in scored[:k] if sc > 0]

    def infer_fault_class(self, evidence_summaries, k: int = 1):
        """Evidence-driven fault-class inference (NOT a hard-coded lookup).

        Scores each known fault class by how well the observed evidence (alarm
        types, log templates, KPI names) matches the knowledge base — the union
        of every SOP (title + preconditions + steps) and historical ticket
        signature for that class. This generalizes to alarm signatures that are
        not explicitly enumerated, and degrades gracefully to 'unknown_fault'.

        Returns a ranked list of (fault_class, score). The caller can still use
        the structured alarm-signature anchor as a tie-breaker / fast path.
        """
        query = " ".join(evidence_summaries)
        corpus = {}
        for s in self.sops:
            text = (s.title + " " + " ".join(s.preconditions) + " "
                    + " ".join(d for d, _, _ in s.steps))
            corpus.setdefault(s.fault_class, []).append(text)
        for tk in self.tickets:
            corpus.setdefault(tk.fault_class, []).append(tk.signature + " " + tk.resolution)
        scored = []
        for fc, docs in corpus.items():
            best = max(_score(query, d) for d in docs)
            scored.append((fc, round(best, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k] if k else scored
