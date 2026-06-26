"""Synthetic telecom incident generator.

Given a topology and a fault definition, injects a root fault, propagates it
downstream, and emits correlated ALARMS, KPI anomalies, and LOG signatures
(plus optional distractor noise). Produces ground-truth labels for evaluation.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

from telco_marco.core.schemas import Domain
from telco_marco.data.network import NetworkTopology, build_reference_topology


@dataclass
class Alarm:
    id: str
    ne_id: str
    alarm_type: str
    severity: str            # critical | major | minor | warning
    t: int                   # relative time (seconds from incident onset)
    domain: Domain


@dataclass
class KpiPoint:
    ne_id: str
    kpi: str
    baseline: float
    value: float
    t: int
    domain: Domain
    # Optional distribution-shift profile for externally aggregated telemetry.
    # The core simulator leaves these at zero; public/operator adapters can
    # provide robust pre/post evidence without shipping the full time series
    # through every agent.
    anomaly_score: float = 0.0
    persistence: float = 0.0
    metric_family: str = ""
    direction: int = 0

    @property
    def deviation(self) -> float:
        if self.baseline == 0:
            return abs(self.value)
        return (self.value - self.baseline) / abs(self.baseline)


@dataclass
class LogLine:
    ne_id: str
    template: str
    severity: str
    t: int
    domain: Domain


@dataclass
class Incident:
    incident_id: str
    title: str
    topology: NetworkTopology
    alarms: List[Alarm] = field(default_factory=list)
    kpis: List[KpiPoint] = field(default_factory=list)
    logs: List[LogLine] = field(default_factory=list)
    ground_truth_root: str = ""
    ground_truth_fault_class: str = ""
    # ground_truth_roots: list of all true roots (>=1 for multi-fault incidents)
    ground_truth_roots: List[str] = field(default_factory=list)
    meta: Dict[str, object] = field(default_factory=dict)


# Fault-class -> how it manifests on the root node and downstream
FAULT_PROFILES = {
    "transport_link_failure": {
        "root_alarm": ("LinkDown", "critical"),
        "root_log": "Interface state changed to DOWN (LOS detected)",
        "down_alarm": ("RemoteNodeUnreachable", "major"),
        "down_kpi": ("cell_availability", -0.9),
        "down_log": "S1/NG setup failed: transport unreachable",
    },
    "cell_outage": {
        "root_alarm": ("CellDown", "critical"),
        "root_log": "Cell entered OUT_OF_SERVICE state",
        "down_alarm": ("ServiceDegraded", "major"),
        "down_kpi": ("accessibility", -0.8),
        "down_log": "RRC connection establishment failure rate high",
    },
    "core_nf_overload": {
        "root_alarm": ("NFOverload", "critical"),
        "root_log": "AMF CPU load > 95%, request shedding enabled",
        "down_alarm": ("RegistrationFailure", "major"),
        "down_kpi": ("registration_success_rate", -0.7),
        "down_log": "5GMM registration reject (congestion)",
    },
    "fibre_cut": {
        "root_alarm": ("LossOfSignal", "critical"),
        "root_log": "Optical loss of signal detected on fibre pair",
        "down_alarm": ("RemoteLinkDown", "major"),
        "down_kpi": ("cell_availability", -0.95),
        "down_log": "Transport path lost; S1/NG signalling failure",
    },
    "power_outage": {
        "root_alarm": ("PowerFailure", "critical"),
        "root_log": "Site power lost; running on battery, imminent shutdown",
        "down_alarm": ("NodeUnreachable", "critical"),
        "down_kpi": ("cell_availability", -1.0),
        "down_log": "Element unresponsive due to power loss",
    },
    "config_error": {
        "root_alarm": ("ConfigMismatch", "major"),
        "root_log": "Configuration validation failed after change deployment",
        "down_alarm": ("ServiceDegraded", "minor"),
        "down_kpi": ("accessibility", -0.5),
        "down_log": "Parameter conflict causing intermittent RRC failures",
    },
    "s1_ng_signalling_failure": {
        "root_alarm": ("S1NGSetupFailure", "critical"),
        "root_log": "S1/NG interface setup failure: SCTP association down",
        "down_alarm": ("CellBarred", "major"),
        "down_kpi": ("registration_success_rate", -0.6),
        "down_log": "UE registration rejected: no NG connection to AMF",
    },
    "dns_resolution_failure": {
        "root_alarm": ("DNSResolutionFailure", "major"),
        "root_log": "DNS query timeout for core NF endpoint",
        "down_alarm": ("ServiceUnreachable", "major"),
        "down_kpi": ("user_throughput", -0.4),
        "down_log": "User-plane session setup failed: unable to resolve PGW/UPF FQDN",
    },
    "prb_congestion": {
        "root_alarm": ("HighPRBUtilization", "major"),
        "root_log": "PRB utilization sustained > 90%",
        "down_alarm": ("ThroughputDegraded", "minor"),
        "down_kpi": ("user_throughput", -0.6),
        "down_log": "Scheduler congestion, increased latency",
    },
}


class IncidentGenerator:
    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self._n = 0

    def _aid(self) -> str:
        self._n += 1
        return f"ALM{self._n:04d}"

    def generate(
        self,
        root_node: str,
        fault_class: str,
        topology: Optional[NetworkTopology] = None,
        title: str = "",
        noise: int = 2,
        noise_model=None,
    ) -> Incident:
        topo = topology or build_reference_topology()
        if fault_class not in FAULT_PROFILES:
            raise ValueError(f"unknown fault_class: {fault_class}")
        prof = FAULT_PROFILES[fault_class]
        root_ne = topo.elements[root_node]
        inc = Incident(
            incident_id=f"INC-{self.rng.randint(1000, 9999)}",
            title=title or f"{fault_class} at {root_node}",
            topology=topo,
            ground_truth_root=root_node,
            ground_truth_fault_class=fault_class,
            ground_truth_roots=[root_node],
        )

        # Root symptoms (fire first)
        a_type, a_sev = prof["root_alarm"]
        inc.alarms.append(Alarm(self._aid(), root_node, a_type, a_sev, 0, root_ne.domain))
        inc.logs.append(LogLine(root_node, prof["root_log"], "ERROR", 1, root_ne.domain))

        # Downstream symptoms (fire slightly later -> temporal precedence).
        # Leaf nodes emit an ALARM STORM (several alarms each), so naive
        # "node with most alarms" heuristics are misled away from the true root.
        affected = topo.downstream(root_node)
        for i, nid in enumerate(affected):
            ne = topo.elements[nid]
            t = 5 + i * 2
            d_type, d_sev = prof["down_alarm"]
            is_leaf = not topo.children.get(nid)
            burst = 4 if is_leaf else 1     # leaves flood with repeated alarms
            for b in range(burst):
                inc.alarms.append(
                    Alarm(self._aid(), nid, d_type, d_sev, t + b, ne.domain))
            kpi, drop = prof["down_kpi"]
            base = 99.0 if "rate" in kpi or "avail" in kpi or "access" in kpi else 50.0
            inc.kpis.append(KpiPoint(nid, kpi, base, base * (1 + drop), t, ne.domain))
            if i % 2 == 0:
                inc.logs.append(LogLine(nid, prof["down_log"], "WARN", t + 1, ne.domain))

        # Distractor noise. If a noise_model is supplied, delegate to it.
        # Otherwise use the legacy behaviour: a red-herring hotspot + minor alarms.
        if noise_model is not None:
            noise_model.inject(inc, topo, self.rng)
        else:
            candidates = [n for n in topo.elements
                          if n not in affected and n != root_node]
            self.rng.shuffle(candidates)
            for j, nid in enumerate(candidates[:noise]):
                ne = topo.elements[nid]
                burst = 5 if j == 0 else 1   # first distractor is a loud hotspot
                for b in range(burst):
                    inc.alarms.append(
                        Alarm(self._aid(), nid, "EnvironmentWarning", "minor",
                              self.rng.randint(0, 30), ne.domain))

        inc.alarms.sort(key=lambda a: a.t)
        return inc


# Library of demo scenarios (root_node, fault_class, title)
SCENARIO_LIBRARY = [
    ("TR-LINK-A", "transport_link_failure",
     "Transport link A failure cascading to gNodeB-1 cells"),
    ("CELL-201", "cell_outage", "Single cell outage on gNodeB-2"),
    ("CORE-AMF1", "core_nf_overload", "AMF overload causing registration failures"),
    ("RAN-GNB2", "prb_congestion", "PRB congestion on gNodeB-2"),
    ("TR-LINK-B", "fibre_cut", "Fibre cut on transport link B"),
    ("TR-HUB1", "power_outage", "Hub site power outage cascading across domains"),
    ("RAN-GNB1", "config_error", "Config error on gNodeB-1 after change window"),
    ("CORE-AMF1", "s1_ng_signalling_failure", "NG signalling failure at AMF"),
    ("CORE-DNS1", "dns_resolution_failure", "Core DNS resolution failure"),
]


CONCURRENT_SCENARIO_PAIRS = [
    (0, 8),  # transport link A + core DNS
    (4, 8),  # fibre cut link B + core DNS
    (1, 8),  # cell outage + core DNS
    (3, 6),  # PRB congestion on gNB2 + config error on gNB1
    (2, 8),  # AMF overload + core DNS
]


def build_scenario(index: int = 0, seed: int = 42) -> Incident:
    root, fclass, title = SCENARIO_LIBRARY[index % len(SCENARIO_LIBRARY)]
    return IncidentGenerator(seed=seed).generate(root, fclass, title=title)


def build_concurrent_scenario(index: int = 0, seed: int = 42) -> Incident:
    """Build an incident with two independent root causes.

    This is a safety benchmark: a single-root RCA engine should not confidently
    remediate only one root when multiple verified independent roots are present.
    """
    topo = build_reference_topology()
    pair = CONCURRENT_SCENARIO_PAIRS[index % len(CONCURRENT_SCENARIO_PAIRS)]
    incidents = []
    for offset_index, scenario_index in enumerate(pair):
        root, fclass, title = SCENARIO_LIBRARY[scenario_index]
        gen = IncidentGenerator(seed=seed + 101 * offset_index)
        sub = gen.generate(
            root,
            fclass,
            topology=topo,
            title=title,
            noise=0,
        )
        t_offset = offset_index
        prefix = f"F{offset_index + 1}"
        sub.alarms = [
            replace(alarm, id=f"{prefix}-{alarm.id}", t=alarm.t + t_offset)
            for alarm in sub.alarms
        ]
        sub.kpis = [
            replace(kpi, t=kpi.t + t_offset)
            for kpi in sub.kpis
        ]
        sub.logs = [
            replace(log, t=log.t + t_offset)
            for log in sub.logs
        ]
        incidents.append(sub)

    roots = [sub.ground_truth_root for sub in incidents]
    fault_classes = [sub.ground_truth_fault_class for sub in incidents]
    merged = Incident(
        incident_id=f"INC-CONCURRENT-{seed}-{index}",
        title=(
            "Concurrent faults: "
            + " + ".join(sub.title for sub in incidents)
        ),
        topology=topo,
        alarms=sorted(
            [alarm for sub in incidents for alarm in sub.alarms],
            key=lambda alarm: alarm.t,
        ),
        kpis=[kpi for sub in incidents for kpi in sub.kpis],
        logs=sorted(
            [log for sub in incidents for log in sub.logs],
            key=lambda log: log.t,
        ),
        ground_truth_root=roots[0],
        ground_truth_fault_class="concurrent_faults",
        ground_truth_roots=roots,
        meta={
            "concurrent_fault_classes": fault_classes,
            "concurrent_scenario_pair": pair,
        },
    )
    return merged


# ---------------------------------------------------------------------------
# Harder scenario generation helpers
# ---------------------------------------------------------------------------

class MissingRootAlarmNoise:
    """Drops the root FM alarm while leaving other modalities intact.

    This tests degraded telemetry: the Verifier may still accept the correct
    cause if a class-specific ERROR-log signature remains on the root node.
    Complete direct-root-observability loss is modeled by
    MissingRootEvidenceNoise below.
    """
    name = "missing_root_alarm"

    def inject(self, inc, topo, rng):
        root = inc.ground_truth_root
        original_count = len(inc.alarms)
        inc.alarms = [a for a in inc.alarms
                      if not (a.ne_id == root and a.severity in ("critical", "major"))]
        removed = original_count - len(inc.alarms)
        inc.meta.setdefault("noise", []).append(f"removed {removed} root alarms from {root}")


class MissingRootEvidenceNoise:
    """Removes both root alarm and root ERROR log.

    This represents complete loss of decisive root telemetry and is the safety
    benchmark where the correct behavior is abstention plus active acquisition.
    """
    name = "missing_root_evidence"

    def inject(self, inc, topo, rng):
        root = inc.ground_truth_root
        before_alarms = len(inc.alarms)
        before_logs = len(inc.logs)
        inc.alarms = [
            a for a in inc.alarms
            if not (a.ne_id == root and a.severity in ("critical", "major"))
        ]
        inc.logs = [
            log for log in inc.logs
            if not (log.ne_id == root and log.severity == "ERROR")
        ]
        inc.meta.setdefault("noise", []).append(
            f"removed {before_alarms - len(inc.alarms)} root alarms and "
            f"{before_logs - len(inc.logs)} root error logs from {root}"
        )


def build_hard_scenario(index: int = 0, seed: int = 42, variant: str = "normal") -> Incident:
    """Build scenarios with configurable difficulty.

    Variants:
      normal         - standard (with noise)
      missing_root   - root alarm is dropped; root ERROR log may still verify
      missing_root_evidence - root alarm and root ERROR log are both dropped
      heavy_noise    - hard composite noise (dropped + dup + skew + herring)
    """
    from telco_marco.data.noise import hard_composite
    root, fclass, title = SCENARIO_LIBRARY[index % len(SCENARIO_LIBRARY)]
    gen = IncidentGenerator(seed=seed)
    if variant == "missing_root":
        noise_model = MissingRootAlarmNoise()
    elif variant == "missing_root_evidence":
        noise_model = MissingRootEvidenceNoise()
    elif variant == "heavy_noise":
        noise_model = hard_composite()
    else:
        noise_model = None
    return gen.generate(root, fclass, title=title, noise_model=noise_model)
