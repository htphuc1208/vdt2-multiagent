"""Telemetry ingestion adapters: the bridge from raw operator data to the
canonical Incident model used by TELCO-MARCO.

The prototype runs on a synthetic generator, but production deployment needs to
ingest live feeds. This module defines a single, narrow contract
(`TelemetryAdapter`) so the EDGAR orchestrator is decoupled from data sources.

Provided implementations:
  * SyntheticAdapter  - wraps the existing synthetic generator (used in demos).
  * DictAdapter       - builds an Incident from plain dict/JSON payloads, e.g.
                        the output of an FM/PM/CMDB ETL job or a Kafka consumer.

Production adapters (FM/PM/CMDB) subclass TelemetryAdapter and implement
`fetch_*`; the canonical mapping logic below is reused. This is the seam where a
real Ericsson ENM / Nokia NetAct / Open5GS feed would be connected.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from telco_marco.core.schemas import Domain, EvidenceKind, InformationRequest
from telco_marco.data.generator import Alarm, Incident, KpiPoint, LogLine
from telco_marco.data.network import NetworkElement, NetworkTopology


class TelemetryAdapter(Protocol):
    """Contract for turning a data source into a canonical Incident."""

    def build_incident(self) -> Incident: ...


class IncidentPayloadError(ValueError):
    """Raised when an external telemetry payload violates the canonical shape."""


@dataclass
class AcquisitionResult:
    """Result of an active telemetry query issued by the EDGAR loop."""
    incident: Incident
    fulfilled_request_ids: List[str] = field(default_factory=list)
    note: str = ""


class ActiveTelemetryProvider(Protocol):
    """Tool-facing contract for uncertainty-driven telemetry acquisition."""

    def acquire(
        self, incident: Incident, requests: List[InformationRequest]
    ) -> AcquisitionResult: ...


class BufferedTelemetryProvider:
    """Deterministic provider for delayed/buffered telemetry and integration tests.

    Production implementations can issue equivalent requests to FM/PM/log
    systems. Only observations matching requested nodes and modalities are
    released into the incident.
    """

    def __init__(self, alarms=None, kpis=None, logs=None):
        self.alarms = list(alarms or [])
        self.kpis = list(kpis or [])
        self.logs = list(logs or [])

    @staticmethod
    def _append_unique(target, additions, key):
        known = {key(item) for item in target}
        for item in additions:
            marker = key(item)
            if marker not in known:
                target.append(copy.deepcopy(item))
                known.add(marker)

    def acquire(
        self, incident: Incident, requests: List[InformationRequest]
    ) -> AcquisitionResult:
        enriched = copy.deepcopy(incident)
        fulfilled = []
        for request in requests:
            kinds = set(request.evidence_kinds)
            matched = False
            if EvidenceKind.ALARM in kinds:
                additions = [a for a in self.alarms if a.ne_id == request.node_ref]
                self._append_unique(enriched.alarms, additions, lambda a: a.id)
                matched = matched or bool(additions)
            if EvidenceKind.KPI in kinds:
                additions = [k for k in self.kpis if k.ne_id == request.node_ref]
                self._append_unique(
                    enriched.kpis,
                    additions,
                    lambda k: (k.ne_id, k.kpi, k.t, k.value),
                )
                matched = matched or bool(additions)
            if EvidenceKind.LOG in kinds:
                additions = [l for l in self.logs if l.ne_id == request.node_ref]
                self._append_unique(
                    enriched.logs,
                    additions,
                    lambda l: (l.ne_id, l.template, l.t),
                )
                matched = matched or bool(additions)
            if matched:
                fulfilled.append(request.id)
        enriched.alarms.sort(key=lambda a: a.t)
        return AcquisitionResult(
            incident=enriched,
            fulfilled_request_ids=fulfilled,
            note=f"released delayed telemetry for {len(fulfilled)} requests",
        )


# ---------------------------------------------------------------------------
# Canonical mapping helpers (shared by all adapters)
# ---------------------------------------------------------------------------
def _domain(value: str) -> Domain:
    try:
        return Domain(value.upper())
    except ValueError:
        return Domain.UNKNOWN


def topology_from_cmdb(elements: List[Dict[str, Any]]) -> NetworkTopology:
    """Build a NetworkTopology from CMDB-style records.

    Each record: {id, name, domain, ne_type, parents:[id,...]}.
    This is exactly the shape a CMDB / inventory export would provide.
    """
    topo = NetworkTopology()
    for rec in elements:
        topo.add(NetworkElement(
            id=rec["id"],
            name=rec.get("name", rec["id"]),
            domain=_domain(rec.get("domain", "UNKNOWN")),
            ne_type=rec.get("ne_type", "unknown"),
            parents=list(rec.get("parents", [])),
        ))
    return topo


def alarms_from_fm(records: List[Dict[str, Any]], topo: NetworkTopology) -> List[Alarm]:
    """Map FM (fault-management) alarm records to canonical Alarms.

    Each record: {id, ne_id, alarm_type, severity, t}. Severity is normalized to
    the canonical {critical, major, minor, warning} set.
    """
    sev_map = {"critical": "critical", "major": "major", "minor": "minor",
               "warning": "warning", "indeterminate": "minor", "cleared": "warning"}
    out = []
    for r in records:
        ne_id = r["ne_id"]
        ne = topo.elements.get(ne_id)
        out.append(Alarm(
            id=r.get("id", f"ALM-{len(out)}"),
            ne_id=ne_id,
            alarm_type=r.get("alarm_type", "Unknown"),
            severity=sev_map.get(str(r.get("severity", "minor")).lower(), "minor"),
            t=int(r.get("t", 0)),
            domain=ne.domain if ne else Domain.UNKNOWN,
        ))
    return out


def kpis_from_pm(records: List[Dict[str, Any]], topo: NetworkTopology) -> List[KpiPoint]:
    """Map PM (performance-management) counters to canonical KpiPoints."""
    out = []
    for r in records:
        ne_id = r["ne_id"]
        ne = topo.elements.get(ne_id)
        out.append(KpiPoint(
            ne_id=ne_id,
            kpi=r["kpi"],
            baseline=float(r.get("baseline", 0.0)),
            value=float(r.get("value", 0.0)),
            t=int(r.get("t", 0)),
            domain=ne.domain if ne else Domain.UNKNOWN,
            anomaly_score=float(r.get("anomaly_score", 0.0)),
            persistence=float(r.get("persistence", 0.0)),
            metric_family=str(r.get("metric_family", "")),
            direction=int(r.get("direction", 0)),
        ))
    return out


def logs_from_records(records: List[Dict[str, Any]], topo: NetworkTopology) -> List[LogLine]:
    out = []
    for r in records:
        ne_id = r["ne_id"]
        ne = topo.elements.get(ne_id)
        out.append(LogLine(
            ne_id=ne_id,
            template=r.get("template", r.get("message", "")),
            severity=str(r.get("severity", "INFO")).upper(),
            t=int(r.get("t", 0)),
            domain=ne.domain if ne else Domain.UNKNOWN,
        ))
    return out


# ---------------------------------------------------------------------------
# Concrete adapters
# ---------------------------------------------------------------------------
class DictAdapter:
    """Builds an Incident from plain dict/JSON payloads.

    Expected payload shape (the output of an FM/PM/CMDB ETL or message bus):

        {
          "incident_id": "INC-123",
          "title": "...",
          "topology": [ {id,name,domain,ne_type,parents}, ... ],   # CMDB
          "alarms":   [ {id,ne_id,alarm_type,severity,t}, ... ],   # FM
          "kpis":     [ {ne_id,kpi,baseline,value,t}, ... ],       # PM
          "logs":     [ {ne_id,template,severity,t}, ... ],
          # ground-truth labels are OPTIONAL and used only for offline eval
          "ground_truth_root": "...",
          "ground_truth_roots": ["..."],  # optional multi-root labels
          "ground_truth_fault_class": "...",
          "meta": {"concurrent_fault_classes": ["..."]},
        }
    """

    def __init__(self, payload: Dict[str, Any]):
        self.payload = payload

    def _validate(self) -> None:
        p = self.payload
        if not isinstance(p, dict):
            raise IncidentPayloadError("incident payload must be a JSON object")
        elements = p.get("topology", [])
        if not isinstance(elements, list) or not elements:
            raise IncidentPayloadError("topology must contain at least one element")

        node_ids = []
        for index, rec in enumerate(elements):
            if not isinstance(rec, dict) or not rec.get("id"):
                raise IncidentPayloadError(
                    f"topology[{index}] must be an object with a non-empty id"
                )
            node_ids.append(rec["id"])
        if len(node_ids) != len(set(node_ids)):
            raise IncidentPayloadError("topology contains duplicate node ids")

        valid_nodes = set(node_ids)
        for index, rec in enumerate(elements):
            unknown = [p for p in rec.get("parents", []) if p not in valid_nodes]
            if unknown:
                raise IncidentPayloadError(
                    f"topology[{index}] references unknown parent(s): "
                    f"{', '.join(unknown)}"
                )

        for collection in ("alarms", "kpis", "logs"):
            records = p.get(collection, [])
            if not isinstance(records, list):
                raise IncidentPayloadError(f"{collection} must be a list")
            for index, rec in enumerate(records):
                if not isinstance(rec, dict):
                    raise IncidentPayloadError(
                        f"{collection}[{index}] must be an object"
                    )
                node = rec.get("ne_id")
                if node not in valid_nodes:
                    raise IncidentPayloadError(
                        f"{collection}[{index}] references unknown node: {node}"
                    )

    def build_incident(self) -> Incident:
        self._validate()
        p = self.payload
        topo = topology_from_cmdb(p.get("topology", []))
        inc = Incident(
            incident_id=p.get("incident_id", "INC-EXT"),
            title=p.get("title", "external incident"),
            topology=topo,
            alarms=alarms_from_fm(p.get("alarms", []), topo),
            kpis=kpis_from_pm(p.get("kpis", []), topo),
            logs=logs_from_records(p.get("logs", []), topo),
            # labels optional — runtime never depends on them (no data leakage)
            ground_truth_root=p.get("ground_truth_root", ""),
            ground_truth_fault_class=p.get("ground_truth_fault_class", ""),
            ground_truth_roots=list(p.get("ground_truth_roots", [])),
            meta=dict(p.get("meta", {})),
        )
        if not inc.ground_truth_roots and inc.ground_truth_root:
            inc.ground_truth_roots = [inc.ground_truth_root]
        inc.alarms.sort(key=lambda a: a.t)
        return inc


class SyntheticAdapter:
    """Wraps the synthetic generator so demos and production share one entry point."""

    def __init__(self, incident: Incident):
        self._incident = incident

    def build_incident(self) -> Incident:
        return self._incident


# ---------------------------------------------------------------------------
# Production adapter template (documentation / extension point)
# ---------------------------------------------------------------------------
class ProductionAdapterTemplate:
    """Skeleton showing how a real operator feed connects.

    Subclass and implement the three fetch_* methods against your FM/PM/CMDB
    APIs (e.g. Ericsson ENM REST, Nokia NetAct, Prometheus/Thanos for PM,
    a CMDB export for topology). The canonical mapping is reused, so the rest of
    TELCO-MARCO (TACG, EWAC, GVL, remediation) works unchanged.
    """

    def __init__(self, incident_window):
        self.window = incident_window

    def fetch_topology(self) -> List[Dict[str, Any]]:    # CMDB / inventory
        raise NotImplementedError("connect to your CMDB export")

    def fetch_alarms(self) -> List[Dict[str, Any]]:      # FM feed
        raise NotImplementedError("connect to your FM / alarm bus")

    def fetch_kpis(self) -> List[Dict[str, Any]]:        # PM feed
        raise NotImplementedError("connect to your PM / counter store")

    def fetch_logs(self) -> List[Dict[str, Any]]:        # log pipeline
        return []

    def build_incident(self) -> Incident:
        return DictAdapter({
            "incident_id": f"INC-{self.window}",
            "title": f"incident window {self.window}",
            "topology": self.fetch_topology(),
            "alarms": self.fetch_alarms(),
            "kpis": self.fetch_kpis(),
            "logs": self.fetch_logs(),
        }).build_incident()
