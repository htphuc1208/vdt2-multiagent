"""Telecom network topology model + simulated state for the prototype.

The topology is a small but realistic multi-domain network:
  CORE (5GC NFs) -> TRANSPORT (rings/links) -> RAN (gNodeBs/cells) -> SERVICE
Faults injected at a node propagate downstream and emit alarms/KPI anomalies/logs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from telco_marco.core.schemas import Domain


@dataclass
class NetworkElement:
    id: str
    name: str
    domain: Domain
    ne_type: str                      # gNodeB, cell, link, router, AMF, UPF, ...
    parents: List[str] = field(default_factory=list)   # upstream dependencies


@dataclass
class NetworkTopology:
    elements: Dict[str, NetworkElement] = field(default_factory=dict)
    children: Dict[str, List[str]] = field(default_factory=dict)

    def add(self, ne: NetworkElement) -> None:
        self.elements[ne.id] = ne
        for p in ne.parents:
            self.children.setdefault(p, []).append(ne.id)

    def downstream(self, node_id: str) -> List[str]:
        """All elements transitively depending on node_id."""
        out, stack = [], list(self.children.get(node_id, []))
        seen = set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            out.append(n)
            stack.extend(self.children.get(n, []))
        return out

    def upstream(self, node_id: str) -> List[str]:
        ne = self.elements.get(node_id)
        return list(ne.parents) if ne else []


def build_reference_topology() -> NetworkTopology:
    """A compact reference network used across demo scenarios."""
    t = NetworkTopology()
    # Core (5GC)
    t.add(NetworkElement("CORE-AMF1", "AMF-1", Domain.CORE, "AMF"))
    t.add(NetworkElement("CORE-UPF1", "UPF-1", Domain.CORE, "UPF"))
    t.add(NetworkElement("CORE-DNS1", "DNS-1", Domain.CORE, "DNS"))
    # Transport (hub + ring)
    t.add(NetworkElement("TR-HUB1", "Hub-Router-1", Domain.TRANSPORT, "router",
                         parents=["CORE-UPF1", "CORE-AMF1"]))
    t.add(NetworkElement("TR-LINK-A", "Transport-Link-A", Domain.TRANSPORT, "link",
                         parents=["TR-HUB1"]))
    t.add(NetworkElement("TR-LINK-B", "Transport-Link-B", Domain.TRANSPORT, "link",
                         parents=["TR-HUB1"]))
    # RAN: two sites, each with gNodeB + cells
    t.add(NetworkElement("RAN-GNB1", "gNodeB-1", Domain.RAN, "gNodeB",
                         parents=["TR-LINK-A"]))
    t.add(NetworkElement("RAN-GNB2", "gNodeB-2", Domain.RAN, "gNodeB",
                         parents=["TR-LINK-B"]))
    for gnb, cells in (("RAN-GNB1", ("CELL-101", "CELL-102")),
                       ("RAN-GNB2", ("CELL-201", "CELL-202"))):
        for c in cells:
            t.add(NetworkElement(c, c, Domain.RAN, "cell", parents=[gnb]))
    # Service (depend on core NFs incl. DNS for FQDN resolution)
    t.add(NetworkElement("SVC-VOICE", "Voice-Service", Domain.SERVICE, "service",
                         parents=["CORE-AMF1", "RAN-GNB1", "RAN-GNB2"]))
    t.add(NetworkElement("SVC-DATA", "Data-Service", Domain.SERVICE, "service",
                         parents=["CORE-UPF1", "CORE-DNS1", "RAN-GNB1", "RAN-GNB2"]))
    return t
