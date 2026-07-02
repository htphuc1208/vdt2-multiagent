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


NOC_SCENARIO_TEMPLATES = {
    "transport_link_failure": {
        "root_alarms": [("TransportPathDegraded", "critical"), ("BearerPathLost", "major")],
        "root_logs": [
            "OTN port reports remote defect indication and traffic blackholing",
            "Backhaul LAG member flapped repeatedly during protection switch",
        ],
        "root_kpis": [("packet_loss", 0.9, "loss"), ("interface_errors", 1.8, "errors")],
        "effect_alarms": [("ServiceReachabilityImpact", "major"), ("PeerUnavailable", "major")],
        "effect_kpis": [("cell_availability", -0.75, "availability")],
        "effect_logs": ["Access service reports upstream transport retries and attach timeout"],
    },
    "cell_outage": {
        "root_alarms": [("RadioSectorUnavailable", "critical"), ("CellOperationalStateLow", "major")],
        "root_logs": [
            "Radio scheduler stopped serving sector after baseband watchdog reset",
            "Cell availability monitor observed repeated no-service intervals",
        ],
        "root_kpis": [("accessibility", -0.85, "accessibility")],
        "effect_alarms": [("SubscriberServiceDegraded", "major"), ("RadioAccessImpact", "major")],
        "effect_kpis": [("rrc_success_rate", -0.7, "accessibility")],
        "effect_logs": ["UE attach path reports radio access failures above threshold"],
    },
    "core_nf_overload": {
        "root_alarms": [("ControlPlaneSaturation", "critical"), ("NFResourcePressure", "major")],
        "root_logs": [
            "AMF worker pool saturated; admission control engaged for new sessions",
            "Control-plane queue latency above NOC threshold with request shedding",
        ],
        "root_kpis": [("cpu_utilization", 0.95, "cpu"), ("session_queue_depth", 1.6, "queue")],
        "effect_alarms": [("MobilityProcedureImpact", "major"), ("RegistrationDegraded", "major")],
        "effect_kpis": [("registration_success_rate", -0.65, "registration")],
        "effect_logs": ["5G registration flow delayed while core control-plane recovers"],
    },
    "fibre_cut": {
        "root_alarms": [("OpticalSpanFault", "critical"), ("TransportLOS", "critical")],
        "root_logs": [
            "OTDR estimate points to external fibre span break on protected route",
            "Optical receiver reports persistent light loss after field work window",
        ],
        "root_kpis": [("rx_power", -0.95, "optical"), ("packet_loss", 1.0, "loss")],
        "effect_alarms": [("DependentNodeIsolated", "major"), ("BackhaulUnavailable", "major")],
        "effect_kpis": [("cell_availability", -0.9, "availability")],
        "effect_logs": ["Dependent node lost backhaul path and entered degraded service"],
    },
    "power_outage": {
        "root_alarms": [("SiteEnergyCritical", "critical"), ("PowerPlantAlarm", "critical")],
        "root_logs": [
            "Rectifier telemetry lost and battery reserve crossed emergency threshold",
            "Site controller reports mains failure followed by load shedding",
        ],
        "root_kpis": [("battery_remaining", -0.9, "power")],
        "effect_alarms": [("ElementUnreachable", "critical"), ("ServiceNodeDown", "major")],
        "effect_kpis": [("cell_availability", -0.95, "availability")],
        "effect_logs": ["Managed element stopped responding after energy alarm cascade"],
    },
    "config_error": {
        "root_alarms": [("ChangeValidationFailed", "major"), ("ConfigDriftDetected", "major")],
        "root_logs": [
            "Post-change audit found neighbor relation mismatch in active config",
            "Parameter rollout completed but consistency check failed on serving cell",
        ],
        "root_kpis": [("accessibility", -0.45, "accessibility")],
        "effect_alarms": [("IntermittentServiceImpact", "minor"), ("PolicyMismatchImpact", "minor")],
        "effect_kpis": [("handover_success_rate", -0.4, "mobility")],
        "effect_logs": ["Mobility procedure intermittently rejected after configuration change"],
    },
    "s1_ng_signalling_failure": {
        "root_alarms": [("ControlPlaneAssociationLost", "critical"), ("SignallingPathFault", "major")],
        "root_logs": [
            "SCTP association churn observed between access node and core endpoint",
            "NG setup retries exhausted after control-plane peer reset",
        ],
        "root_kpis": [("sctp_retransmits", 1.4, "signalling")],
        "effect_alarms": [("AccessRegistrationImpact", "major"), ("CellServiceRestricted", "major")],
        "effect_kpis": [("registration_success_rate", -0.55, "registration")],
        "effect_logs": ["Registration flow waits on control-plane association recovery"],
    },
    "dns_resolution_failure": {
        "root_alarms": [("NameServiceErrorRateHigh", "major"), ("ResolverLatencyCritical", "major")],
        "root_logs": [
            "Resolver timeout for core service FQDN with cache miss amplification",
            "DNS worker pool reports SERVFAIL spike for telecom service discovery",
        ],
        "root_kpis": [("dns_latency", 1.7, "dns"), ("dns_error_rate", 1.2, "dns")],
        "effect_alarms": [("ServiceDiscoveryImpact", "major"), ("SessionSetupImpact", "major")],
        "effect_kpis": [("user_throughput", -0.35, "throughput")],
        "effect_logs": ["Session setup delayed because service endpoint resolution failed"],
    },
    "prb_congestion": {
        "root_alarms": [("RadioResourcePressure", "major"), ("CapacityHotspot", "major")],
        "root_logs": [
            "Scheduler reports sustained resource pressure during traffic surge",
            "Radio admission control reduced bearer grants in congested sector",
        ],
        "root_kpis": [("prb_utilization", 0.92, "prb"), ("user_throughput", -0.55, "throughput")],
        "effect_alarms": [("ThroughputExperienceDegraded", "minor"), ("LatencySloImpact", "minor")],
        "effect_kpis": [("user_throughput", -0.5, "throughput")],
        "effect_logs": ["Bearer scheduling delay increased during capacity hotspot"],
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
        if fault_class not in NOC_SCENARIO_TEMPLATES:
            raise ValueError(f"unknown fault_class: {fault_class}")
        template = NOC_SCENARIO_TEMPLATES[fault_class]
        root_ne = topo.elements[root_node]
        inc = Incident(
            incident_id=f"INC-{self.rng.randint(1000, 9999)}",
            title=title or f"{fault_class} at {root_node}",
            topology=topo,
            ground_truth_root=root_node,
            ground_truth_fault_class=fault_class,
            ground_truth_roots=[root_node],
        )

        # Root symptoms fire first, but alarm/log wording varies by incident so
        # diagnosis cannot solve the simulator through a one-to-one lookup.
        a_type, a_sev = self.rng.choice(template["root_alarms"])
        inc.alarms.append(
            Alarm(self._aid(), root_node, a_type, a_sev, 0, root_ne.domain)
        )
        inc.logs.append(
            LogLine(
                root_node,
                self.rng.choice(template["root_logs"]),
                "ERROR",
                1,
                root_ne.domain,
            )
        )
        for index, (kpi, delta, family) in enumerate(template.get("root_kpis", [])[:2]):
            base = 100.0 if delta < 0 else 50.0
            value = max(0.0, base * (1 + delta))
            inc.kpis.append(
                KpiPoint(
                    root_node,
                    kpi,
                    base,
                    value,
                    index + 1,
                    root_ne.domain,
                    anomaly_score=abs(delta) * 8.0,
                    persistence=0.45,
                    metric_family=family,
                    direction=-1 if delta < 0 else 1,
                )
            )

        # Downstream symptoms (fire slightly later -> temporal precedence).
        # Leaf nodes emit an ALARM STORM (several alarms each), so naive
        # "node with most alarms" heuristics are misled away from the true root.
        affected = topo.downstream(root_node)
        for i, nid in enumerate(affected):
            ne = topo.elements[nid]
            t = 5 + i * 2
            d_type, d_sev = self.rng.choice(template["effect_alarms"])
            is_leaf = not topo.children.get(nid)
            burst = 4 if is_leaf else 1     # leaves flood with repeated alarms
            for b in range(burst):
                inc.alarms.append(
                    Alarm(self._aid(), nid, d_type, d_sev, t + b, ne.domain))
            kpi, drop, family = self.rng.choice(template["effect_kpis"])
            base = (
                99.0 if "rate" in kpi or "avail" in kpi or "access" in kpi
                else 50.0
            )
            inc.kpis.append(
                KpiPoint(
                    nid,
                    kpi,
                    base,
                    max(0.0, base * (1 + drop)),
                    t,
                    ne.domain,
                    anomaly_score=abs(drop) * 6.0,
                    persistence=0.35,
                    metric_family=family,
                    direction=-1 if drop < 0 else 1,
                )
            )
            if i % 2 == 0:
                inc.logs.append(
                    LogLine(
                        nid,
                        self.rng.choice(template["effect_logs"]),
                        "WARN",
                        t + 1,
                        ne.domain,
                    )
                )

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
    cause if grounded ERROR-log/KPI evidence remains on the root node.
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
