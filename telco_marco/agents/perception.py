"""Perception agents: turn raw telecom data into typed Evidence on the blackboard.

  AlarmAgent    - normalize/correlate alarms, find earliest (root) alarm
  KpiAgent      - detect KPI anomalies and quantify impact
  LogAgent      - extract error log signatures
  TopologyAgent - compute blast radius / affected sub-network
"""
from __future__ import annotations

from collections import Counter
from typing import List

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.schemas import Domain, Evidence, EvidenceKind
from telco_marco.data.generator import Incident


class AlarmAgent:
    name = "alarm_agent"

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        crit = [a for a in inc.alarms if a.severity in ("critical", "major")]
        crit.sort(key=lambda a: a.t)
        for a in inc.alarms:
            bb.add_evidence(Evidence(
                kind=EvidenceKind.ALARM,
                summary=f"{a.alarm_type} ({a.severity}) on {a.ne_id} @t={a.t}s",
                source_agent=self.name,
                payload={"alarm_id": a.id, "type": a.alarm_type,
                         "severity": a.severity, "t": a.t},
                node_ref=a.ne_id, domain=a.domain, strength="retrieved",
            ))
        earliest = crit[0] if crit else None
        bb.log("EVIDENCE", self.name,
               f"Ingested {len(inc.alarms)} alarms; "
               f"earliest critical/major: "
               f"{earliest.alarm_type+'@'+earliest.ne_id if earliest else 'none'}",
               earliest_node=earliest.ne_id if earliest else None)


class KpiAgent:
    name = "kpi_agent"

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        anomalies = 0
        for k in inc.kpis:
            statistically_anomalous = (
                k.anomaly_score >= 3.0 and k.persistence >= 0.10
            )
            if abs(k.deviation) > 0.2 or statistically_anomalous:
                anomalies += 1
                bb.add_evidence(Evidence(
                    kind=EvidenceKind.KPI,
                    summary=f"{k.kpi} {k.deviation:+.0%} on {k.ne_id} "
                            f"({k.baseline:.0f}->{k.value:.1f}) @t={k.t}s",
                    source_agent=self.name,
                    payload={"kpi": k.kpi, "deviation": k.deviation,
                             "value": k.value, "baseline": k.baseline, "t": k.t,
                             "anomaly_score": k.anomaly_score,
                             "persistence": k.persistence,
                             "metric_family": k.metric_family,
                             "direction": k.direction},
                    node_ref=k.ne_id, domain=k.domain, strength="retrieved",
                ))
        bb.log("EVIDENCE", self.name, f"Detected {anomalies} KPI anomalies")


class LogAgent:
    name = "log_agent"

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        for lg in inc.logs:
            if lg.severity in ("ERROR", "WARN"):
                bb.add_evidence(Evidence(
                    kind=EvidenceKind.LOG,
                    summary=f"[{lg.severity}] {lg.ne_id}: {lg.template} @t={lg.t}s",
                    source_agent=self.name,
                    payload={"template": lg.template, "severity": lg.severity, "t": lg.t},
                    node_ref=lg.ne_id, domain=lg.domain, strength="retrieved",
                ))
        bb.log("EVIDENCE", self.name, f"Extracted {len(inc.logs)} log signatures")


class TopologyAgent:
    name = "topology_agent"

    def perceive(self, bb: Blackboard, inc: Incident) -> None:
        topo = inc.topology
        affected_nodes = {e.node_ref for e in bb.evidence.values() if e.node_ref}
        # blast radius summary
        bb.add_evidence(Evidence(
            kind=EvidenceKind.TOPOLOGY,
            summary=f"Affected sub-network spans {len(affected_nodes)} NEs "
                    f"across {len({topo.elements[n].domain for n in affected_nodes if n in topo.elements})} domains",
            source_agent=self.name,
            payload={"affected": sorted(affected_nodes)},
            domain=Domain.UNKNOWN, strength="retrieved",
        ))
        bb.log("EVIDENCE", self.name,
               f"Computed blast radius over {len(affected_nodes)} NEs")


def run_perception(bb: Blackboard, inc: Incident) -> None:
    AlarmAgent().perceive(bb, inc)
    KpiAgent().perceive(bb, inc)
    LogAgent().perceive(bb, inc)
    TopologyAgent().perceive(bb, inc)
