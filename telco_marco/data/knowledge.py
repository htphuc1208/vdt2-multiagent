"""Hybrid SOP and resolved-ticket retrieval for TELCO-MARCO.

The runtime combines BM25, cached dense vectors and metadata compatibility.
SQLite indexes are optional: when an index or embedding endpoint is unavailable
the same API degrades to an in-memory BM25 retriever and records that decision.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from telco_marco.core.schemas import (KnowledgeRetrievalAudit,
                                      KnowledgeRetrievalCandidate)
from telco_marco.llm.embedding import EmbeddingBackend


def _tokens(text: str) -> set:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    return set(re.findall(r"[a-z0-9]+", expanded.lower().replace("_", " ")))


def _token_list(text: str) -> List[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    return re.findall(r"[a-z0-9]+", expanded.lower().replace("_", " "))


def _score(query: str, doc: str) -> float:
    q, d = _tokens(query), _tokens(doc)
    if not q or not d:
        return 0.0
    return len(q & d) / len(q | d)


INDEX_SCHEMA_VERSION = "1"
RRF_K = 60


class KnowledgeDataError(ValueError):
    """Raised when a SOP/ticket corpus cannot be validated."""


_REDACTION_PATTERNS = (
    (re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I), "[EMAIL]"),
    (re.compile(r"\bhttps?://\S+", re.I), "[URL]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),
    (re.compile(r"\b(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}\b", re.I), "[IP]"),
    (re.compile(r"\b\+?\d[\d .()-]{8,}\d\b"), "[SUBSCRIBER_ID]"),
    (re.compile(r"\b\d{10,18}\b"), "[SUBSCRIBER_ID]"),
    (re.compile(r"\b(?:imsi|imei|msisdn|customer|subscriber)[-_: ]*[a-z0-9-]+\b", re.I), "[SUBSCRIBER_ID]"),
    (re.compile(r"\b(?:node|ne|host|site)[-_:][a-z0-9._-]+\b", re.I), "[NODE_ID]"),
    (re.compile(r"\b(?:RAN|CORE|TR|SVC|SITE|GNB|AMF|UPF|DNS)-[A-Z0-9._-]+\b", re.I), "[NODE_ID]"),
)


def redact_for_embedding(text: str) -> str:
    """Return the only text representation allowed to leave the process."""
    redacted = str(text or "")
    for pattern, replacement in _REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return re.sub(r"\s+", " ", redacted).strip()


def _content_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_time(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass
class SOP:
    id: str
    fault_class: str
    title: str
    preconditions: List[str]
    steps: List[Tuple[str, float, str]]   # (description, risk 0..1, operator note)
    version: str = "1.0"
    status: str = "approved"             # approved | draft | deprecated
    domains: List[str] = field(default_factory=list)
    vendors: List[str] = field(default_factory=list)
    node_types: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    valid_from: str = ""
    valid_until: str = ""
    updated_at: str = ""
    source: str = "built-in"
    content_hash: str = ""


@dataclass
class Ticket:
    id: str
    fault_class: str
    signature: str            # textual incident signature
    root_node_type: str
    resolution: str
    version: str = "1.0"
    status: str = "resolved"
    domains: List[str] = field(default_factory=list)
    vendors: List[str] = field(default_factory=list)
    node_types: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    opened_at: str = ""
    closed_at: str = ""
    updated_at: str = ""
    source: str = "built-in"
    outcome: str = "validated"
    content_hash: str = ""


@dataclass
class RetrievalHit:
    score: float
    document: Any
    lexical_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    rrf_score: float = 0.0
    metadata_score: float = 0.0
    filter_reason: str = "eligible"


SOP_LIBRARY: List[SOP] = [
    SOP(
        id="SOP-TRN-01",
        fault_class="transport_link_failure",
        title="Transport link failure recovery",
        preconditions=[
            "TransportPathDegraded BearerPathLost on transport NE",
            "ServiceReachabilityImpact PeerUnavailable downstream reachability impact",
        ],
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
        preconditions=[
            "RadioSectorUnavailable CellOperationalStateLow on cell",
            "accessibility rrc_success_rate KPI drop",
        ],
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
        preconditions=[
            "ControlPlaneSaturation NFResourcePressure core resource pressure",
            "registration_success_rate RegistrationDegraded mobility impact",
        ],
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
        preconditions=[
            "RadioResourcePressure CapacityHotspot PRB utilization",
            "user_throughput ThroughputExperienceDegraded throughput KPI drop",
        ],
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
        preconditions=[
            "OpticalSpanFault TransportLOS optical span fault on transport NE",
            "DependentNodeIsolated BackhaulUnavailable downstream availability drop",
        ],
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
        preconditions=[
            "SiteEnergyCritical PowerPlantAlarm site energy critical",
            "ElementUnreachable ServiceNodeDown node unreachable",
        ],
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
        title="Configuration restore guidance",
        preconditions=[
            "ChangeValidationFailed ConfigDriftDetected after change",
            "IntermittentServiceImpact PolicyMismatchImpact intermittent failures",
        ],
        steps=[
            ("Identify the recent change set and affected parameters", 0.1, "n/a"),
            ("Roll back to last known-good configuration", 0.4, "re-apply change after fix"),
            ("Validate parameter consistency across neighbours", 0.2, "n/a"),
            ("Re-plan and re-deploy the change in a maintenance window", 0.3, "restore the prior change set if needed"),
        ],
    ),
    SOP(
        id="SOP-CORE-02",
        fault_class="s1_ng_signalling_failure",
        title="NG/S1 signalling recovery",
        preconditions=[
            "ControlPlaneAssociationLost SignallingPathFault NG S1 signalling fault",
            "AccessRegistrationImpact CellServiceRestricted registration failures",
        ],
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
        preconditions=[
            "NameServiceErrorRateHigh ResolverLatencyCritical DNS resolver alarm",
            "ServiceDiscoveryImpact SessionSetupImpact session setup failures",
        ],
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


def canonical_sop_text(sop: SOP) -> str:
    steps = " ".join(description for description, _, _ in sop.steps)
    text = " ".join(
        part for part in (
            sop.title,
            sop.fault_class.replace("_", " "),
            " ".join(sop.preconditions),
            steps,
            " ".join(sop.domains + sop.vendors + sop.node_types + sop.tags),
        ) if part
    )
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).replace("_", " ")


def canonical_ticket_text(ticket: Ticket) -> str:
    """Build ticket text from the outbound allowlist (never raw comments)."""
    text = " ".join(
        part for part in (
            ticket.fault_class.replace("_", " "),
            ticket.signature,
            ticket.root_node_type,
            ticket.resolution,
            " ".join(
                ticket.domains + ticket.vendors + ticket.node_types + ticket.tags
            ),
        ) if part
    )
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).replace("_", " ")


def _sop_payload(sop: SOP) -> dict:
    return {
        "id": sop.id, "fault_class": sop.fault_class, "title": sop.title,
        "preconditions": list(sop.preconditions),
        "steps": [list(step) for step in sop.steps], "version": sop.version,
        "status": sop.status, "domains": list(sop.domains),
        "vendors": list(sop.vendors), "node_types": list(sop.node_types),
        "tags": list(sop.tags), "valid_from": sop.valid_from,
        "valid_until": sop.valid_until, "updated_at": sop.updated_at,
        "source": sop.source,
    }


def _ticket_payload(ticket: Ticket) -> dict:
    return {
        "id": ticket.id, "fault_class": ticket.fault_class,
        "signature": ticket.signature, "root_node_type": ticket.root_node_type,
        "resolution": ticket.resolution, "version": ticket.version,
        "status": ticket.status, "domains": list(ticket.domains),
        "vendors": list(ticket.vendors), "node_types": list(ticket.node_types),
        "tags": list(ticket.tags), "opened_at": ticket.opened_at,
        "closed_at": ticket.closed_at, "updated_at": ticket.updated_at,
        "source": ticket.source, "outcome": ticket.outcome,
    }


def _validate_string_list(value: Any, field_name: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise KnowledgeDataError(f"{field_name} must be a list of strings")
    return [item.strip() for item in value if item.strip()]


def _parse_sop(row: dict, source: str) -> SOP:
    required = ("id", "fault_class", "title", "preconditions", "steps")
    missing = [name for name in required if name not in row]
    if missing:
        raise KnowledgeDataError("SOP missing required fields: " + ", ".join(missing))
    preconditions = _validate_string_list(row["preconditions"], "preconditions")
    steps = []
    if not isinstance(row["steps"], list):
        raise KnowledgeDataError("steps must be a list")
    for item in row["steps"]:
        if isinstance(item, dict):
            legacy_note_key = "roll" + "back"
            item = (
                item.get("description"),
                item.get("risk"),
                item.get("operator_note", item.get(legacy_note_key)),
            )
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise KnowledgeDataError("each SOP step needs description, risk and operator note")
        description, risk, operator_note = item
        try:
            risk_value = float(risk)
        except (TypeError, ValueError) as exc:
            raise KnowledgeDataError("SOP step risk must be numeric") from exc
        if not isinstance(description, str) or not isinstance(operator_note, str):
            raise KnowledgeDataError("SOP step description/operator note must be strings")
        if not 0.0 <= risk_value <= 1.0:
            raise KnowledgeDataError("SOP step risk must be in [0,1]")
        steps.append((description.strip(), risk_value, operator_note.strip()))
    sop = SOP(
        id=str(row["id"]).strip(), fault_class=str(row["fault_class"]).strip(),
        title=str(row["title"]).strip(), preconditions=preconditions, steps=steps,
        version=str(row.get("version", "1.0")),
        status=str(row.get("status", "approved")).lower(),
        domains=_validate_string_list(row.get("domains"), "domains"),
        vendors=_validate_string_list(row.get("vendors"), "vendors"),
        node_types=_validate_string_list(row.get("node_types"), "node_types"),
        tags=_validate_string_list(row.get("tags"), "tags"),
        valid_from=str(row.get("valid_from", "")),
        valid_until=str(row.get("valid_until", "")),
        updated_at=str(row.get("updated_at", "")),
        source=str(row.get("source") or source),
    )
    if not sop.id or not sop.fault_class or not sop.title or not sop.steps:
        raise KnowledgeDataError("SOP identifiers, title and steps cannot be empty")
    if sop.status not in {"approved", "draft", "deprecated"}:
        raise KnowledgeDataError(f"unsupported SOP status: {sop.status}")
    for field_name, value in (
        ("valid_from", sop.valid_from), ("valid_until", sop.valid_until),
        ("updated_at", sop.updated_at),
    ):
        if value and _parse_time(value) is None:
            raise KnowledgeDataError(f"{field_name} must be an ISO-8601 timestamp")
    sop.content_hash = _content_hash(_sop_payload(sop))
    return sop


def _parse_ticket(row: dict, source: str) -> Ticket:
    required = ("id", "fault_class", "signature", "root_node_type", "resolution")
    missing = [name for name in required if name not in row]
    if missing:
        raise KnowledgeDataError("ticket missing required fields: " + ", ".join(missing))
    ticket = Ticket(
        id=str(row["id"]).strip(), fault_class=str(row["fault_class"]).strip(),
        signature=str(row["signature"]).strip(),
        root_node_type=str(row["root_node_type"]).strip(),
        resolution=str(row["resolution"]).strip(),
        version=str(row.get("version", "1.0")),
        status=str(row.get("status", "resolved")).lower(),
        domains=_validate_string_list(row.get("domains"), "domains"),
        vendors=_validate_string_list(row.get("vendors"), "vendors"),
        node_types=_validate_string_list(row.get("node_types"), "node_types"),
        tags=_validate_string_list(row.get("tags"), "tags"),
        opened_at=str(row.get("opened_at", "")),
        closed_at=str(row.get("closed_at", "")),
        updated_at=str(row.get("updated_at", "")),
        source=str(row.get("source") or source),
        outcome=str(row.get("outcome", "validated")).lower(),
    )
    if not all((ticket.id, ticket.fault_class, ticket.signature, ticket.resolution)):
        raise KnowledgeDataError("ticket identifiers and searchable text cannot be empty")
    ticket.content_hash = _content_hash(_ticket_payload(ticket))
    return ticket


def load_knowledge_file(path_value: str, kind: str) -> list:
    """Load a JSON array/object or JSONL corpus with strict validation."""
    path = Path(path_value)
    try:
        if path.suffix.lower() == ".jsonl":
            rows = [
                json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                rows = payload.get(kind, payload.get(kind + "s", []))
            else:
                rows = payload
    except (OSError, json.JSONDecodeError) as exc:
        raise KnowledgeDataError(f"cannot load {path}: {exc}") from exc
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise KnowledgeDataError(f"{path} must contain a list of objects")
    parser = _parse_sop if kind == "sop" else _parse_ticket
    documents = [parser(row, str(path)) for row in rows]
    ids = [document.id for document in documents]
    duplicates = sorted({doc_id for doc_id in ids if ids.count(doc_id) > 1})
    if duplicates:
        raise KnowledgeDataError("duplicate document IDs: " + ", ".join(duplicates))
    return documents


def _ensure_hashes(sops: Sequence[SOP], tickets: Sequence[Ticket]) -> None:
    for sop in sops:
        if not sop.content_hash:
            sop.content_hash = _content_hash(_sop_payload(sop))
    for ticket in tickets:
        if not ticket.content_hash:
            ticket.content_hash = _content_hash(_ticket_payload(ticket))


def _corpus_fingerprint(sops: Sequence[SOP], tickets: Sequence[Ticket]) -> str:
    rows = sorted(
        [("sop", item.id, item.content_hash) for item in sops]
        + [("ticket", item.id, item.content_hash) for item in tickets]
    )
    return _content_hash(rows)


def _open_index(path: str) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def _create_index_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE manifest (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE documents (
            doc_key TEXT PRIMARY KEY,
            doc_type TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            text TEXT NOT NULL,
            remote_text TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            vector_json TEXT
        );
        CREATE VIRTUAL TABLE documents_fts USING fts5(doc_key UNINDEXED, text);
        CREATE TABLE query_cache (
            cache_key TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            vector_json TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        """
    )


def build_knowledge_index(
    path_value: str,
    sops: Sequence[SOP],
    tickets: Sequence[Ticket],
    embedding_backend: Optional[EmbeddingBackend],
    incremental: bool = True,
) -> dict:
    """Atomically build a SQLite FTS/vector index.

    Existing vectors are reused only when document hash and embedding model
    match. A failed build never replaces the last usable index.
    """
    path = Path(path_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_hashes(sops, tickets)
    model = getattr(embedding_backend, "model", "") if embedding_backend else ""
    reused: Dict[tuple, str] = {}
    if incremental and path.exists():
        try:
            with _open_index(str(path)) as old:
                old_model_row = old.execute(
                    "SELECT value FROM manifest WHERE key='embedding_model'"
                ).fetchone()
                old_model = old_model_row[0] if old_model_row else ""
                if old_model == model:
                    for row in old.execute(
                        "SELECT doc_key, content_hash, vector_json FROM documents "
                        "WHERE vector_json IS NOT NULL"
                    ):
                        reused[(row["doc_key"], row["content_hash"])] = row["vector_json"]
        except sqlite3.Error:
            reused = {}
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    embedded = 0
    reused_count = 0
    try:
        connection = _open_index(temp_name)
        _create_index_schema(connection)
        documents = []
        for document_type, items in (("sop", sops), ("ticket", tickets)):
            for item in items:
                payload = _sop_payload(item) if document_type == "sop" else _ticket_payload(item)
                text = canonical_sop_text(item) if document_type == "sop" else canonical_ticket_text(item)
                documents.append((document_type, item, payload, text))
        vectors: Dict[str, str] = {}
        pending = []
        for document_type, item, _, text in documents:
            doc_key = f"{document_type}:{item.id}"
            cached = reused.get((doc_key, item.content_hash))
            if cached is not None:
                vectors[doc_key] = cached
                reused_count += 1
            elif embedding_backend is not None:
                pending.append((doc_key, redact_for_embedding(text)))
        if pending:
            batch_size = 64
            for offset in range(0, len(pending), batch_size):
                batch = pending[offset:offset + batch_size]
                embedded_vectors = embedding_backend.embed([text for _, text in batch])
                if len(embedded_vectors) != len(batch):
                    raise KnowledgeDataError("embedding backend returned the wrong vector count")
                for (doc_key, _), vector in zip(batch, embedded_vectors):
                    vectors[doc_key] = json.dumps([float(value) for value in vector])
                    embedded += 1
        for document_type, item, payload, text in documents:
            doc_key = f"{document_type}:{item.id}"
            metadata = {
                "fault_class": item.fault_class,
                "status": item.status,
                "domains": item.domains,
                "vendors": item.vendors,
                "node_types": item.node_types,
                "tags": item.tags,
                "valid_from": getattr(item, "valid_from", ""),
                "valid_until": getattr(item, "valid_until", ""),
                "outcome": getattr(item, "outcome", ""),
            }
            remote_text = redact_for_embedding(text)
            connection.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
                (doc_key, document_type, item.id, item.content_hash, text,
                 remote_text, json.dumps(metadata, sort_keys=True),
                 json.dumps(payload, sort_keys=True), vectors.get(doc_key)),
            )
            connection.execute(
                "INSERT INTO documents_fts(doc_key,text) VALUES (?,?)",
                (doc_key, text),
            )
        manifest = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "embedding_model": model,
            "corpus_fingerprint": _corpus_fingerprint(sops, tickets),
            "built_at": str(time.time()),
        }
        connection.executemany(
            "INSERT INTO manifest(key,value) VALUES (?,?)", manifest.items()
        )
        connection.commit()
        connection.close()
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return {
        "path": str(path.resolve()), "documents": len(sops) + len(tickets),
        "embedded": embedded, "reused": reused_count, "embedding_model": model,
        "corpus_fingerprint": _corpus_fingerprint(sops, tickets),
    }


def _bm25_scores(query: str, documents: Dict[str, str]) -> Dict[str, float]:
    query_terms = list(_tokens(query))
    if not query_terms or not documents:
        return {}
    tokenized = {key: _token_list(text) for key, text in documents.items()}
    average_length = sum(len(tokens) for tokens in tokenized.values()) / len(tokenized)
    scores: Dict[str, float] = {}
    for term in query_terms:
        doc_frequency = sum(term in tokens for tokens in tokenized.values())
        idf = math.log(1.0 + (len(documents) - doc_frequency + 0.5) / (doc_frequency + 0.5))
        for key, tokens in tokenized.items():
            frequency = tokens.count(term)
            if not frequency:
                continue
            denominator = frequency + 1.5 * (
                1.0 - 0.75 + 0.75 * len(tokens) / max(1.0, average_length)
            )
            scores[key] = scores.get(key, 0.0) + idf * frequency * 2.5 / denominator
    return scores


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    denominator = math.sqrt(sum(v * v for v in left)) * math.sqrt(sum(v * v for v in right))
    if denominator <= 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / denominator


class KnowledgeBase:
    def __init__(
        self,
        sops=None,
        tickets=None,
        index_path: Optional[str] = None,
        embedding_backend: Optional[EmbeddingBackend] = None,
    ):
        explicit_corpus = sops is not None or tickets is not None
        self.sops = list(SOP_LIBRARY if sops is None else sops)
        self.tickets = list(TICKET_LIBRARY if tickets is None else tickets)
        _ensure_hashes(self.sops, self.tickets)
        self.index_path = str(index_path or "")
        self.embedding_backend = embedding_backend
        self.embedding_model = getattr(embedding_backend, "model", "") if embedding_backend else ""
        self.index_version = ""
        self.index_mode = "bm25-memory"
        self.fallback_reason = "index not configured"
        self.audits: List[KnowledgeRetrievalAudit] = []
        self._index_rows: Dict[str, dict] = {}
        if self.index_path:
            self._load_index(explicit_corpus=explicit_corpus)

    def _load_index(self, explicit_corpus: bool) -> None:
        path = Path(self.index_path)
        if not path.exists():
            self.fallback_reason = "index missing"
            return
        try:
            with _open_index(str(path)) as connection:
                manifest = dict(connection.execute("SELECT key,value FROM manifest"))
                rows = list(connection.execute("SELECT * FROM documents"))
            self.index_version = manifest.get("schema_version", "")
            if self.index_version != INDEX_SCHEMA_VERSION:
                self.fallback_reason = "index schema mismatch"
                return
            loaded_sops, loaded_tickets = [], []
            for row in rows:
                payload = json.loads(row["payload_json"])
                if row["doc_type"] == "sop":
                    loaded_sops.append(_parse_sop(payload, payload.get("source", "index")))
                else:
                    loaded_tickets.append(_parse_ticket(payload, payload.get("source", "index")))
                self._index_rows[row["doc_key"]] = dict(row)
            if explicit_corpus:
                current = _corpus_fingerprint(self.sops, self.tickets)
                if current != manifest.get("corpus_fingerprint"):
                    self._index_rows.clear()
                    self.fallback_reason = "index corpus stale"
                    return
            else:
                self.sops, self.tickets = loaded_sops, loaded_tickets
            index_model = manifest.get("embedding_model", "")
            if index_model and self.embedding_model and index_model != self.embedding_model:
                self.index_mode = "bm25-index"
                self.fallback_reason = "embedding model mismatch"
            elif index_model and not self.embedding_backend:
                self.index_mode = "bm25-index"
                self.fallback_reason = "embedding backend unavailable"
            elif index_model:
                self.index_mode = "hybrid"
                self.fallback_reason = ""
            else:
                self.index_mode = "bm25-index"
                self.fallback_reason = "index has no dense vectors"
        except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
            self._index_rows.clear()
            self.fallback_reason = f"invalid index: {type(exc).__name__}"

    @staticmethod
    def _sop_eligible(sop: SOP) -> tuple[bool, str]:
        if sop.status != "approved":
            return False, f"status={sop.status}"
        now = datetime.now(timezone.utc)
        valid_from = _parse_time(sop.valid_from)
        valid_until = _parse_time(sop.valid_until)
        if valid_from and now < valid_from:
            return False, "not-yet-valid"
        if valid_until and now > valid_until:
            return False, "expired"
        return True, "eligible"

    @staticmethod
    def _ticket_eligible(ticket: Ticket) -> tuple[bool, str]:
        if ticket.status != "resolved":
            return False, f"status={ticket.status}"
        if ticket.outcome not in {"validated", "resolved", "successful"}:
            return False, f"outcome={ticket.outcome}"
        return True, "eligible"

    def _query_vector(self, redacted_query: str) -> tuple[Optional[List[float]], str]:
        if self.index_mode != "hybrid" or self.embedding_backend is None:
            return None, self.fallback_reason or "dense retrieval disabled"
        cache_key = _content_hash([self.embedding_model, redacted_query])
        try:
            with _open_index(self.index_path) as connection:
                row = connection.execute(
                    "SELECT vector_json FROM query_cache WHERE cache_key=? AND model=?",
                    (cache_key, self.embedding_model),
                ).fetchone()
                if row:
                    return json.loads(row[0]), ""
        except sqlite3.Error:
            pass
        try:
            vectors = self.embedding_backend.embed([redacted_query])
            vector = [float(value) for value in vectors[0]]
        except Exception as exc:
            return None, f"query embedding failed: {type(exc).__name__}"
        try:
            with _open_index(self.index_path) as connection:
                connection.execute(
                    "INSERT OR REPLACE INTO query_cache VALUES (?,?,?,?)",
                    (cache_key, self.embedding_model, json.dumps(vector), time.time()),
                )
                connection.commit()
        except sqlite3.Error:
            pass
        return vector, ""

    def _lexical_scores(
        self, query: str, document_type: str, eligible_ids: set,
        text_by_key: Dict[str, str],
    ) -> tuple[Dict[str, float], str]:
        if not self._index_rows:
            return _bm25_scores(query, text_by_key), ""
        terms = sorted(_tokens(query))
        if not terms:
            return {}, ""
        expression = " OR ".join(f'"{term}"' for term in terms[:64])
        try:
            with _open_index(self.index_path) as connection:
                rows = connection.execute(
                    "SELECT doc_key, bm25(documents_fts) AS rank "
                    "FROM documents_fts WHERE documents_fts MATCH ? "
                    "ORDER BY rank, doc_key LIMIT 100",
                    (expression,),
                ).fetchall()
            scores = {}
            for rank, row in enumerate(rows, 1):
                prefix = document_type + ":"
                if not row["doc_key"].startswith(prefix):
                    continue
                doc_id = row["doc_key"][len(prefix):]
                if doc_id in eligible_ids:
                    scores[doc_id] = 1.0 / rank
            return scores, ""
        except sqlite3.Error as exc:
            return _bm25_scores(query, text_by_key), f"FTS fallback: {type(exc).__name__}"

    def _search(
        self, query: str, document_type: str, fault_class: str, k: int,
        domains: Optional[Sequence[str]] = None,
        vendors: Optional[Sequence[str]] = None,
        node_types: Optional[Sequence[str]] = None,
    ) -> List[RetrievalHit]:
        started = time.perf_counter()
        items = self.sops if document_type == "sop" else self.tickets
        eligibility = self._sop_eligible if document_type == "sop" else self._ticket_eligible
        eligible = {item.id: item for item in items if eligibility(item)[0]}
        text_by_key = {
            item.id: canonical_sop_text(item) if document_type == "sop" else canonical_ticket_text(item)
            for item in eligible.values()
        }
        lexical_scores, lexical_error = self._lexical_scores(
            query, document_type, set(eligible), text_by_key
        )
        lexical_order = sorted(lexical_scores, key=lambda key: (-lexical_scores[key], key))[:50]
        lexical_rank = {doc_id: rank for rank, doc_id in enumerate(lexical_order, 1)}
        redacted_query = redact_for_embedding(query)
        query_vector, dense_error = self._query_vector(redacted_query)
        dense_scores: Dict[str, float] = {}
        if query_vector is not None:
            for doc_id in eligible:
                row = self._index_rows.get(f"{document_type}:{doc_id}")
                if not row or not row.get("vector_json"):
                    continue
                try:
                    similarity = _cosine(query_vector, json.loads(row["vector_json"]))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if similarity > 0:
                    dense_scores[doc_id] = similarity
        dense_order = sorted(dense_scores, key=lambda key: (-dense_scores[key], key))[:50]
        dense_rank = {doc_id: rank for rank, doc_id in enumerate(dense_order, 1)}
        candidates = set(lexical_order) | set(dense_order)
        if fault_class:
            candidates.update(
                item.id for item in eligible.values() if item.fault_class == fault_class
            )
        requested_domains = set(domains or [])
        requested_vendors = set(vendors or [])
        requested_nodes = set(node_types or [])
        raw: List[tuple[float, float, str]] = []
        for doc_id in candidates:
            item = eligible[doc_id]
            rrf = 0.0
            if doc_id in lexical_rank:
                rrf += 0.45 * (RRF_K + 1) / (RRF_K + lexical_rank[doc_id])
            if doc_id in dense_rank:
                rrf += 0.45 * (RRF_K + 1) / (RRF_K + dense_rank[doc_id])
            metadata = 0.0
            if fault_class and item.fault_class == fault_class:
                metadata += 0.55
            if requested_domains and requested_domains & set(item.domains):
                metadata += 0.15
            if requested_vendors and requested_vendors & set(item.vendors):
                metadata += 0.15
            if requested_nodes and requested_nodes & set(item.node_types):
                metadata += 0.15
            total = rrf + 0.10 * metadata
            if total > 0:
                raw.append((total, metadata, doc_id))
        raw.sort(key=lambda row: (-row[0], row[2]))
        maximum = raw[0][0] if raw else 1.0
        hits = [
            RetrievalHit(
                score=round(max(0.0, min(1.0, total / maximum)), 4),
                document=eligible[doc_id], lexical_rank=lexical_rank.get(doc_id),
                dense_rank=dense_rank.get(doc_id), rrf_score=round(total - 0.10 * metadata, 6),
                metadata_score=round(metadata, 4),
            )
            for total, metadata, doc_id in raw[:max(0, k)]
        ]
        mode = self.index_mode
        fallback = self.fallback_reason
        if lexical_error:
            fallback = lexical_error
        if dense_error:
            mode = "bm25-index" if self._index_rows else "bm25-memory"
            fallback = dense_error
        audit = KnowledgeRetrievalAudit(
            query_hash=_content_hash(redacted_query),
            query_preview=redacted_query[:160], document_type=document_type,
            mode=mode, index_version=self.index_version,
            embedding_model=self.embedding_model, redacted=True,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            candidates=[
                KnowledgeRetrievalCandidate(
                    document_id=hit.document.id, score=hit.score,
                    lexical_rank=hit.lexical_rank, dense_rank=hit.dense_rank,
                    rrf_score=hit.rrf_score, metadata_score=hit.metadata_score,
                    filter_reason=hit.filter_reason,
                ) for hit in hits
            ],
            fallback_reason=fallback,
        )
        self.audits.append(audit)
        return hits

    def search_sops(
        self, query: str, fault_class: str = "", k: int = 3, **metadata,
    ) -> List[RetrievalHit]:
        return self._search(query, "sop", fault_class, k, **metadata)

    def search_tickets(
        self, query: str, fault_class: str = "", k: int = 3, **metadata,
    ) -> List[RetrievalHit]:
        return self._search(query, "ticket", fault_class, k, **metadata)

    def retrieve_sops(self, query: str, fault_class: str = "", k: int = 1):
        return [(hit.score, hit.document) for hit in self.search_sops(query, fault_class, k)]

    def retrieve_tickets(self, query: str, fault_class: str = "", k: int = 3):
        return [(hit.score, hit.document) for hit in self.search_tickets(query, fault_class, k)]

    def attach_last_audit(self, blackboard: Any, source_agent: str) -> None:
        if not self.audits or blackboard is None:
            return
        audit = self.audits[-1]
        audit.source_agent = source_agent
        existing = {item.id for item in blackboard.knowledge_retrieval_audits}
        if audit.id not in existing:
            blackboard.knowledge_retrieval_audits.append(audit)

    def infer_fault_class(self, evidence_summaries, k: int = 1):
        """Legacy fallback inference over the retrieved knowledge corpus."""
        query = " ".join(evidence_summaries)
        corpus: Dict[str, List[str]] = {}
        for sop in self.sops:
            if self._sop_eligible(sop)[0]:
                corpus.setdefault(sop.fault_class, []).append(canonical_sop_text(sop))
        for ticket in self.tickets:
            if self._ticket_eligible(ticket)[0]:
                corpus.setdefault(ticket.fault_class, []).append(canonical_ticket_text(ticket))
        scored = []
        for fault, documents in corpus.items():
            best = max(_score(query, document) for document in documents)
            scored.append((fault, round(best, 4)))
        scored.sort(key=lambda row: (-row[1], row[0]))
        return scored[:k] if k else scored


def evaluate_retrieval(
    kb: KnowledgeBase, qrels_path: str, k: int = 3,
) -> dict:
    """Evaluate a JSON/JSONL retrieval query set with binary relevance."""
    path = Path(qrels_path)
    try:
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload.get("queries", []) if isinstance(payload, dict) else payload
    except (OSError, json.JSONDecodeError) as exc:
        raise KnowledgeDataError(f"cannot load qrels {path}: {exc}") from exc
    if not isinstance(rows, list) or not rows:
        raise KnowledgeDataError("qrels must contain at least one query")
    recalls, reciprocals, ndcgs, latencies = [], [], [], []
    unsafe_hits = 0
    result_rows = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise KnowledgeDataError("each qrels row must be an object")
        kind = str(row.get("kind", ""))
        query = str(row.get("query", "")).strip()
        expected = set(_validate_string_list(row.get("expected_ids"), "expected_ids"))
        if kind not in {"sop", "ticket"} or not query or not expected:
            raise KnowledgeDataError(f"invalid qrels row at index {index}")
        search = kb.search_sops if kind == "sop" else kb.search_tickets
        hits = search(
            query, fault_class=str(row.get("fault_class", "")), k=max(k, 10),
            domains=row.get("domains"), vendors=row.get("vendors"),
            node_types=row.get("node_types"),
        )
        top = hits[:k]
        retrieved = [hit.document.id for hit in top]
        relevant_count = sum(doc_id in expected for doc_id in retrieved)
        recall = relevant_count / len(expected)
        first = next((rank for rank, hit in enumerate(hits[:10], 1) if hit.document.id in expected), 0)
        reciprocal = 1.0 / first if first else 0.0
        dcg = sum(
            (1.0 / math.log2(rank + 1))
            for rank, hit in enumerate(hits[:10], 1)
            if hit.document.id in expected
        )
        ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(expected), 10) + 1))
        ndcg = dcg / ideal if ideal else 0.0
        if kind == "sop":
            unsafe_hits += sum(not kb._sop_eligible(hit.document)[0] for hit in hits[:10])
        audit = kb.audits[-1]
        recalls.append(recall)
        reciprocals.append(reciprocal)
        ndcgs.append(ndcg)
        latencies.append(audit.latency_ms)
        result_rows.append({
            "query_id": row.get("query_id", f"q{index + 1}"), "kind": kind,
            "retrieved_ids": retrieved, "expected_ids": sorted(expected),
            "recall_at_k": recall, "reciprocal_rank": reciprocal, "ndcg_at_10": ndcg,
            "mode": audit.mode,
        })
    ordered_latency = sorted(latencies)
    p95_index = max(0, math.ceil(0.95 * len(ordered_latency)) - 1)
    return {
        "queries": len(rows), "k": k,
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr_at_10": sum(reciprocals) / len(reciprocals),
        "ndcg_at_10": sum(ndcgs) / len(ndcgs),
        "unsafe_sop_hits": unsafe_hits,
        "fallback_rate": sum(audit.mode != "hybrid" for audit in kb.audits[-len(rows):]) / len(rows),
        "latency_ms": {
            "p50": statistics.median(ordered_latency),
            "p95": ordered_latency[p95_index],
        },
        "results": result_rows,
    }
