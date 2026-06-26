"""Topology-Aware Causal Graph (TACG).

Nodes = network elements + observed symptoms anchored to them.
Edges = causal/dependency relations (topology + temporal precedence).

The TACG constrains hypothesis generation: a candidate root cause must be
topologically capable of producing the observed symptom set. Causal propagation
back-traces symptoms to the minimal set of root nodes (parsimony).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set

from telco_marco.data.network import NetworkTopology


@dataclass
class TACG:
    topology: NetworkTopology
    symptoms: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    first_symptom_time: Dict[str, int] = field(default_factory=dict)

    def anchor_symptom(self, node_id: str, label: str, t: int) -> None:
        self.symptoms[node_id].append(label)
        if node_id not in self.first_symptom_time or t < self.first_symptom_time[node_id]:
            self.first_symptom_time[node_id] = t

    def symptom_nodes(self) -> Set[str]:
        return set(self.symptoms.keys())

    def can_explain(self, root: str, target: str) -> bool:
        """True if `root` can causally reach `target` (downstream) or is target."""
        if root == target:
            return True
        return target in set(self.topology.downstream(root))

    def explained_symptoms(self, root: str) -> Set[str]:
        reach = set(self.topology.downstream(root)) | {root}
        return self.symptom_nodes() & reach

    def candidate_roots(self) -> List[str]:
        """Nodes that, by topology, could be the common cause of symptoms.

        Ranked by (#explained symptoms desc, earliest symptom time asc, depth asc).
        Parsimony: a higher-up node explaining many symptoms is preferred, but a
        node must itself show or be upstream of the earliest symptom.
        """
        sym = self.symptom_nodes()
        if not sym:
            return []
        scored = []
        for nid in self.topology.elements:
            explained = self.explained_symptoms(nid)
            if not explained:
                continue
            t_root = self.first_symptom_time.get(nid, 10**6)
            scored.append((nid, len(explained), t_root))
        # prefer more explained symptoms, then earlier onset
        scored.sort(key=lambda x: (-x[1], x[2]))
        return [nid for nid, _, _ in scored]


    def specificity(self, root: str) -> float:
        """Parsimony: penalize roots whose blast radius is far larger than the
        actually-observed symptom set (i.e. over-broad upstream candidates).

        specificity = |explained symptoms| / |reachable set (incl. root)|
        A tight, specific root scores ~1.0; an over-broad upstream node scores low.
        """
        reach = set(self.topology.downstream(root)) | {root}
        if not reach:
            return 0.0
        return len(self.explained_symptoms(root)) / len(reach)

    def coverage(self, root: str) -> float:
        sym = self.symptom_nodes()
        if not sym:
            return 0.0
        return len(self.explained_symptoms(root)) / len(sym)


def build_tacg_from_incident(incident) -> TACG:
    """Populate a TACG from an incident's alarms/KPIs/logs (symptom anchoring)."""
    g = TACG(topology=incident.topology)
    for a in incident.alarms:
        g.anchor_symptom(a.ne_id, f"alarm:{a.alarm_type}({a.severity})", a.t)
    for k in incident.kpis:
        if (
            abs(k.deviation) > 0.2
            or (k.anomaly_score >= 3.0 and k.persistence >= 0.10)
        ):
            g.anchor_symptom(k.ne_id, f"kpi:{k.kpi}_dev={k.deviation:+.0%}", k.t)
    for lg in incident.logs:
        g.anchor_symptom(lg.ne_id, f"log:{lg.severity}", lg.t)
    return g
