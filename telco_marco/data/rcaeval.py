"""Adapter for public RCAEval datasets.

RCAEval RE1 stores one failure case as:

    {service}_{fault}/{repeat}/data.csv
    [{service}_{fault}/{repeat}/simple_data.csv]
    {service}_{fault}/{repeat}/inject_time.txt

Only the outer adapter reads the directory label for offline scoring. The
generated ``Incident`` contains robust pre/post telemetry profiles but no label
inside its inference metadata. The benchmark runner subsequently strips the
typed ground-truth fields before invoking any method.

Dataset source: https://zenodo.org/records/14590730
Expected MD5:
  * RE1-OB.zip: 47cce26ed24140e8974e68f9db2a5e9c
  * RE1-SS.zip: d2b15cbd3bb3cf6ec5f3cc65f7fac225
  * RE1-TT.zip: 48a26925ce47fd4bcfbedbae4f31475b

RCAEval RE2/RE3 Zenodo archives store one failure case as
``{service}_{fault}/{instance}`` with ``simple_metrics.csv`` (plus the raw
``metrics.csv``), aggregate ``logts.csv``/``tracets_*.csv`` files, raw
``logs.csv``/``traces.csv`` where available, and ``inject_time.txt``. The
Figshare/test layout may instead provide one flat case directory with
``metrics.json``. The adapter supports both layouts and keeps all labels
outside inference metadata; the benchmark runner strips typed ground truth
again before invoking methods.

Supported public slices:
  * RE1-OB: Online Boutique (raw compact metric CSV).
  * RE1-SS: Sock Shop (uses RCAEval's normalized simple_data.csv).
  * RE1-TT: Train Ticket (uses RCAEval's normalized simple_data.csv).
  * RE2/RE3 variants for OB/SS/TT with metric profiles plus log/trace summaries.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

from telco_marco.core.schemas import Domain
from telco_marco.data.generator import Incident, KpiPoint, LogLine
from telco_marco.data.network import NetworkElement, NetworkTopology


RCAEvalPath = Union[str, Path]


@dataclass
class RCAEvalCase:
    case_id: str
    split: str
    tags: List[str]
    incident: Incident
    baro_root: str
    baro_fault_class: str
    multi_source_baro_root: str = ""
    multi_source_baro_fault_class: str = ""


def build_online_boutique_topology() -> NetworkTopology:
    """Static dependency graph of the official Online Boutique services."""
    topology = NetworkTopology()
    independent = (
        "adservice",
        "currencyservice",
        "emailservice",
        "paymentservice",
        "productcatalogservice",
        "shippingservice",
        "redis",
    )
    for service in independent:
        topology.add(NetworkElement(
            service, service, Domain.SERVICE, "microservice"
        ))
    topology.add(NetworkElement(
        "cartservice", "cartservice", Domain.SERVICE, "microservice",
        parents=["redis"],
    ))
    topology.add(NetworkElement(
        "recommendationservice", "recommendationservice",
        Domain.SERVICE, "microservice",
        parents=["productcatalogservice"],
    ))
    topology.add(NetworkElement(
        "checkoutservice", "checkoutservice", Domain.SERVICE, "microservice",
        parents=[
            "cartservice",
            "productcatalogservice",
            "currencyservice",
            "shippingservice",
            "paymentservice",
            "emailservice",
        ],
    ))
    topology.add(NetworkElement(
        "frontend", "frontend", Domain.SERVICE, "microservice",
        parents=[
            "adservice",
            "cartservice",
            "checkoutservice",
            "currencyservice",
            "productcatalogservice",
            "recommendationservice",
            "shippingservice",
        ],
    ))
    topology.add(NetworkElement(
        "frontend-external", "frontend-external", Domain.SERVICE, "endpoint",
        parents=["frontend"],
    ))
    return topology


def build_sock_shop_topology() -> NetworkTopology:
    """Static dependency graph for the Sock Shop demo microservices.

    ``parents`` are direct dependencies. RCAEval RE1-SS contains five injected
    root services (carts/catalogue/orders/payment/user) and also reports
    database, queue, and exporter metrics. Keeping the dependency graph explicit
    lets TACG distinguish an upstream/root service from a downstream symptom.
    """
    topology = NetworkTopology()
    independent = (
        "carts-db",
        "catalogue-db",
        "orders-db",
        "payment",
        "rabbitmq",
        "session-db",
        "user-db",
    )
    for service in independent:
        topology.add(NetworkElement(
            service, service, Domain.SERVICE, "microservice"
        ))
    topology.add(NetworkElement(
        "carts", "carts", Domain.SERVICE, "microservice",
        parents=["carts-db"],
    ))
    topology.add(NetworkElement(
        "catalogue", "catalogue", Domain.SERVICE, "microservice",
        parents=["catalogue-db"],
    ))
    topology.add(NetworkElement(
        "user", "user", Domain.SERVICE, "microservice",
        parents=["user-db"],
    ))
    topology.add(NetworkElement(
        "queue-master", "queue-master", Domain.SERVICE, "microservice",
        parents=["rabbitmq"],
    ))
    topology.add(NetworkElement(
        "rabbitmq-exporter", "rabbitmq-exporter", Domain.SERVICE,
        "exporter", parents=["rabbitmq"],
    ))
    topology.add(NetworkElement(
        "shipping", "shipping", Domain.SERVICE, "microservice",
        parents=["queue-master"],
    ))
    topology.add(NetworkElement(
        "orders", "orders", Domain.SERVICE, "microservice",
        parents=["orders-db", "payment", "shipping", "user", "carts"],
    ))
    topology.add(NetworkElement(
        "front-end", "front-end", Domain.SERVICE, "microservice",
        parents=["carts", "catalogue", "orders", "user"],
    ))
    return topology


def build_train_ticket_topology() -> NetworkTopology:
    """Conservative service-level graph for the Train Ticket demo system.

    RCAEval RE1-TT contains 64 metric-emitting components, including services
    and backing stores. The graph below keeps all components explicit, adds
    service->database ownership edges where names match, and encodes the main
    user-facing dependency paths around the five injected root services
    (auth/order/route/train/travel). It is intentionally conservative: edges
    are only used as causal support, while direct metric-profile evidence
    remains the dominant signal.
    """
    topology = NetworkTopology()
    services = (
        "ts-admin-basic-info-service",
        "ts-admin-order-service",
        "ts-admin-route-service",
        "ts-admin-travel-service",
        "ts-admin-user-service",
        "ts-assurance-mongo",
        "ts-assurance-service",
        "ts-auth-mongo",
        "ts-auth-service",
        "ts-avatar-service",
        "ts-basic-service",
        "ts-cancel-service",
        "ts-config-mongo",
        "ts-config-service",
        "ts-consign-mongo",
        "ts-consign-price-mongo",
        "ts-consign-price-service",
        "ts-consign-service",
        "ts-contacts-mongo",
        "ts-contacts-service",
        "ts-execute-service",
        "ts-food-map-mongo",
        "ts-food-map-service",
        "ts-food-mongo",
        "ts-food-service",
        "ts-inside-payment-mongo",
        "ts-inside-payment-service",
        "ts-news-service",
        "ts-notification-service",
        "ts-order-mongo",
        "ts-order-other-mongo",
        "ts-order-other-service",
        "ts-order-service",
        "ts-payment-mongo",
        "ts-payment-service",
        "ts-preserve-other-service",
        "ts-preserve-service",
        "ts-price-mongo",
        "ts-price-service",
        "ts-rebook-service",
        "ts-route-mongo",
        "ts-route-plan-service",
        "ts-route-service",
        "ts-seat-service",
        "ts-security-mongo",
        "ts-security-service",
        "ts-station-mongo",
        "ts-station-service",
        "ts-ticket-office-mongo",
        "ts-ticket-office-service",
        "ts-ticketinfo-service",
        "ts-train-mongo",
        "ts-train-service",
        "ts-travel-mongo",
        "ts-travel-plan-service",
        "ts-travel-service",
        "ts-travel2-mongo",
        "ts-travel2-service",
        "ts-ui-dashboard",
        "ts-user-mongo",
        "ts-user-service",
        "ts-verification-code-service",
        "ts-voucher-mysql",
        "ts-voucher-service",
    )
    data_stores = {
        service for service in services
        if service.endswith("-mongo") or service.endswith("-mysql")
    }
    explicit_parents = {
        "ts-admin-basic-info-service": [
            "ts-basic-service",
            "ts-route-service",
            "ts-station-service",
            "ts-train-service",
        ],
        "ts-admin-order-service": ["ts-order-service"],
        "ts-admin-route-service": ["ts-route-service"],
        "ts-admin-travel-service": ["ts-travel-service", "ts-travel2-service"],
        "ts-admin-user-service": ["ts-auth-service", "ts-user-service"],
        "ts-assurance-service": ["ts-order-service"],
        "ts-cancel-service": ["ts-order-service"],
        "ts-consign-price-service": ["ts-consign-service"],
        "ts-consign-service": ["ts-order-service"],
        "ts-food-map-service": ["ts-food-service"],
        "ts-order-service": ["ts-auth-service", "ts-payment-service"],
        "ts-preserve-service": [
            "ts-auth-service",
            "ts-order-service",
            "ts-route-service",
            "ts-train-service",
            "ts-travel-service",
        ],
        "ts-preserve-other-service": [
            "ts-auth-service",
            "ts-order-other-service",
            "ts-route-service",
            "ts-train-service",
            "ts-travel2-service",
        ],
        "ts-price-service": ["ts-route-service", "ts-train-service"],
        "ts-rebook-service": ["ts-order-service", "ts-travel-service"],
        "ts-route-plan-service": ["ts-route-service", "ts-travel-service"],
        "ts-seat-service": ["ts-train-service", "ts-travel-service"],
        "ts-ticketinfo-service": [
            "ts-order-service",
            "ts-route-service",
            "ts-train-service",
            "ts-travel-service",
        ],
        "ts-travel-plan-service": [
            "ts-route-plan-service",
            "ts-travel-service",
        ],
        "ts-travel-service": [
            "ts-route-service",
            "ts-station-service",
            "ts-train-service",
        ],
        "ts-travel2-service": [
            "ts-route-service",
            "ts-station-service",
            "ts-train-service",
        ],
        "ts-ui-dashboard": [
            "ts-auth-service",
            "ts-order-service",
            "ts-route-service",
            "ts-train-service",
            "ts-travel-service",
            "ts-user-service",
        ],
        "ts-user-service": ["ts-auth-service", "ts-contacts-service"],
        "ts-verification-code-service": ["ts-auth-service"],
        "ts-voucher-service": ["ts-user-service"],
    }
    for service in services:
        stem = service
        if service.endswith("-service"):
            stem = service[:-len("-service")]
        candidate_store = (
            f"{stem}-mongo",
            f"{stem}-mysql",
        )
        parents = list(explicit_parents.get(service, []))
        for store in candidate_store:
            if store in data_stores and store not in parents:
                parents.insert(0, store)
        ne_type = "database" if service in data_stores else "microservice"
        topology.add(NetworkElement(
            service, service, Domain.SERVICE, ne_type, parents=parents
        ))
    return topology


def build_re1_topology(system: str) -> NetworkTopology:
    if system.endswith("-OB"):
        return build_online_boutique_topology()
    if system.endswith("-SS"):
        return build_sock_shop_topology()
    if system.endswith("-TT"):
        return build_train_ticket_topology()
    raise ValueError(f"unsupported RCAEval system: {system}")


def build_rcaeval_topology(system: str) -> NetworkTopology:
    return build_re1_topology(system)


_METRIC_SUFFIXES = (
    ("_latency-90", "latency"),
    ("_latency-50", "latency"),
    ("_latency", "latency"),
    ("_diskio", "diskio"),
    ("_workload", "workload"),
    ("_error", "error"),
    ("_cpu", "cpu"),
    ("_mem", "mem"),
    ("_socket", "socket"),
    ("_load", "load"),
)


def split_metric_name(name: str) -> Tuple[str, str]:
    for suffix, family in _METRIC_SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)], family
    return "", ""


def _quantile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _finite(value: str) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _read_windows(
    csv_path: Path,
    inject_time: int,
    normal_window: int,
    anomaly_window: int,
) -> Tuple[List[str], Dict[int, List[float]], Dict[int, List[float]], List[int]]:
    """Read bounded windows without loading the complete CSV into memory."""
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"empty RCAEval CSV: {csv_path}") from exc

        metric_indices = []
        seen_names = set()
        for index, name in enumerate(header):
            if name == "time" or name in seen_names:
                continue
            # RCAEval's official read_data() removes median latency and keeps
            # p90 latency before every baseline evaluation.
            if name.endswith("_latency-50"):
                continue
            service, family = split_metric_name(name)
            if service and family:
                metric_indices.append(index)
                seen_names.add(name)

        normal = {
            index: deque(maxlen=normal_window) for index in metric_indices
        }
        anomalous: Dict[int, List[float]] = {
            index: [] for index in metric_indices
        }
        post_times = []
        last_values: Dict[int, float] = {}
        for row in reader:
            if not row:
                continue
            timestamp_value = _finite(row[0])
            if timestamp_value is None:
                continue
            timestamp = int(timestamp_value)
            in_post = timestamp >= inject_time
            if in_post and len(post_times) >= anomaly_window:
                break
            if in_post:
                post_times.append(timestamp)
            for index in metric_indices:
                value = _finite(row[index]) if index < len(row) else None
                if value is None:
                    value = last_values.get(index, 0.0)
                last_values[index] = value
                if in_post:
                    anomalous[index].append(value)
                else:
                    normal[index].append(value)
        return (
            header,
            {index: list(values) for index, values in normal.items()},
            anomalous,
            post_times,
        )


def _profile_metric(
    pre: List[float],
    post: List[float],
    post_times: List[int],
    inject_time: int,
) -> Optional[Dict[str, float]]:
    if len(pre) < 20 or len(post) < 20:
        return None
    pre_median = statistics.median(pre)
    post_median = statistics.median(post)
    mad = statistics.median(abs(value - pre_median) for value in pre)
    pre_std = statistics.pstdev(pre)
    scale = max(
        1.4826 * mad,
        0.1 * pre_std,
        abs(pre_median) * 1e-6,
        1e-9,
    )
    zscores = [(value - pre_median) / scale for value in post]
    shift = abs(post_median - pre_median) / scale
    persistence = sum(abs(value) > 3.0 for value in zscores) / len(zscores)
    score = shift * (0.25 + 0.75 * persistence)
    direction = (
        1 if post_median > pre_median
        else -1 if post_median < pre_median
        else 0
    )
    onset = 0
    for index, zscore in enumerate(zscores):
        if abs(zscore) > 3.0:
            timestamp = post_times[index] if index < len(post_times) else inject_time
            onset = max(0, timestamp - inject_time)
            break
    return {
        "baseline": pre_median,
        "value": post_median,
        "score": score,
        "persistence": persistence,
        "direction": direction,
        "onset": onset,
    }


def _baro_score(pre: List[float], post: List[float]) -> float:
    """BARO's positive max after RobustScaler (median/IQR) normalization."""
    if len(pre) < 20 or len(post) < 20:
        return float("-inf")
    if max(pre) == min(pre) or max(post) == min(post):
        return float("-inf")
    median = statistics.median(pre)
    scale = _quantile(pre, 0.75) - _quantile(pre, 0.25)
    # sklearn's _handle_zeros_in_scale treats numerically near-constant
    # features as unit-scale, not only exactly-zero IQRs.
    if abs(scale) < 10.0 * sys.float_info.epsilon:
        scale = 1.0
    return max((value - median) / scale for value in post)


def _build_metric_profiles(
    header: List[str],
    normal: Dict[int, List[float]],
    anomalous: Dict[int, List[float]],
    post_times: List[int],
    inject_time: int,
    topology: NetworkTopology,
    min_anomaly_score: float,
    min_persistence: float,
) -> Tuple[List[KpiPoint], str, str]:
    """Build bounded incident KPIs and the compatible BARO top prediction."""
    profiles = []
    baro_rank = []
    for index, pre in normal.items():
        name = header[index]
        service, family = split_metric_name(name)
        if service not in topology.elements:
            continue
        post = anomalous.get(index, [])
        profile = _profile_metric(pre, post, post_times, inject_time)
        if profile is not None:
            profiles.append((profile["score"], name, service, family, profile))
        baro_pre, baro_post = pre, post
        if family == "mem":
            # RCAEval converts bytes to MB before RobustScaler. The unit matters
            # when sklearn falls back to a scale of one for a zero IQR.
            baro_pre = [value / 1e6 for value in pre]
            baro_post = [value / 1e6 for value in post]
        baro_rank.append((
            _baro_score(baro_pre, baro_post),
            name,
            service,
            family,
        ))

    selected = [
        entry for entry in profiles
        if entry[0] >= min_anomaly_score
        and entry[4]["persistence"] >= min_persistence
    ]
    if not selected and profiles:
        selected = [max(profiles)]
    kpis = [
        KpiPoint(
            ne_id=service,
            kpi=name,
            baseline=profile["baseline"],
            value=profile["value"],
            t=int(profile["onset"]),
            domain=Domain.SERVICE,
            anomaly_score=round(float(score), 6),
            persistence=round(float(profile["persistence"]), 6),
            metric_family=family,
            direction=int(profile["direction"]),
        )
        for score, name, service, family, profile
        in sorted(selected, reverse=True)
    ]
    valid_baro = [entry for entry in baro_rank if math.isfinite(entry[0])]
    if not valid_baro:
        return kpis, "", ""
    _score, _metric, root, family = max(
        valid_baro,
        key=lambda entry: entry[0],
    )
    return kpis, root, family


def _truth_fault_class(injected_fault: str) -> str:
    # RCAEval's own fine-grained evaluator maps both network faults to latency
    # and disk stress to the disk-I/O root-cause indicator.
    return {
        "delay": "latency",
        "loss": "latency",
        "disk": "diskio",
    }.get(injected_fault, injected_fault)


def _case_csv_path(case_path: Path, system: str) -> Path:
    # RE1-SS/TT ship normalized simple_data.csv with consistent suffix names;
    # RE1-OB already uses a compact suffix-compatible data.csv.
    simple = case_path / "simple_data.csv"
    if system in {"RE1-SS", "RE1-TT"} and simple.is_file():
        return simple
    return case_path / "data.csv"


def _infer_system_from_path(case_path: Path) -> str:
    for parent in [case_path, *case_path.parents]:
        if parent.name in {"RE1-OB", "RE1-SS", "RE1-TT"}:
            return parent.name
    return "RE1-OB"


def load_re1_case(
    case_dir: RCAEvalPath,
    system: Optional[str] = None,
    normal_window: int = 300,
    anomaly_window: int = 300,
    min_anomaly_score: float = 3.0,
    min_persistence: float = 0.10,
) -> RCAEvalCase:
    case_path = Path(case_dir)
    system = system or _infer_system_from_path(case_path)
    csv_path = _case_csv_path(case_path, system)
    if not csv_path.is_file():
        raise ValueError(f"missing RCAEval CSV in {case_path}")
    if not (case_path / "inject_time.txt").is_file():
        raise ValueError(f"missing inject_time.txt in {case_path}")
    try:
        root_service, injected_fault = case_path.parent.name.rsplit("_", 1)
        repeat = int(case_path.name)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"unexpected RCAEval case path: {case_path}"
        ) from exc

    inject_time = int((case_path / "inject_time.txt").read_text().strip())
    header, normal, anomalous, post_times = _read_windows(
        csv_path,
        inject_time,
        normal_window,
        anomaly_window,
    )
    topology = build_re1_topology(system)
    kpis, baro_root, baro_family = _build_metric_profiles(
        header,
        normal,
        anomalous,
        post_times,
        inject_time,
        topology,
        min_anomaly_score,
        min_persistence,
    )

    truth_fault = _truth_fault_class(injected_fault)
    case_id = f"RCAEval-{system}-{case_path.parent.name}-{repeat}"
    incident = Incident(
        incident_id=case_id,
        title=f"RCAEval {system} failure case {repeat}",
        topology=topology,
        kpis=kpis,
        ground_truth_root=root_service,
        ground_truth_roots=[root_service],
        ground_truth_fault_class=truth_fault,
        meta={
            "dataset": f"RCAEval-{system}",
            "rcaeval_system": system,
            "profile_verification": True,
            "normal_window": normal_window,
            "anomaly_window": anomaly_window,
            "inject_time": inject_time,
            "metric_csv": csv_path.name,
        },
    )
    return RCAEvalCase(
        case_id=case_id,
        split="calibration" if repeat <= 2 else "test",
        tags=["public", "RCAEval", system, injected_fault],
        incident=incident,
        baro_root=baro_root,
        baro_fault_class=baro_family,
    )


def load_re1_ob_case(
    case_dir: RCAEvalPath,
    normal_window: int = 300,
    anomaly_window: int = 300,
    min_anomaly_score: float = 3.0,
    min_persistence: float = 0.10,
) -> RCAEvalCase:
    return load_re1_case(
        case_dir,
        system="RE1-OB",
        normal_window=normal_window,
        anomaly_window=anomaly_window,
        min_anomaly_score=min_anomaly_score,
        min_persistence=min_persistence,
    )


def _read_inject_time(case_path: Path) -> int:
    try:
        return int((case_path / "inject_time.txt").read_text().strip())
    except FileNotFoundError as exc:
        raise ValueError(f"missing inject_time.txt in {case_path}") from exc


def _relative_time(value, inject_time: int) -> int:
    parsed = 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0
    # Raw RCAEval logs use nanoseconds and traces may use milliseconds while
    # inject_time.txt is in seconds.
    while parsed > 100_000_000_000 and inject_time < 100_000_000_000:
        parsed /= 1000.0
    if parsed > inject_time:
        return int(parsed - inject_time)
    return int(parsed)


def _case_identity(case_path: Path, system: str) -> Tuple[str, str, int]:
    """Infer root service, injected fault and instance across RCAEval layouts."""
    name = case_path.name
    if name.isdigit() and "_" in case_path.parent.name:
        label_dir = case_path.parent.name
        # Some RE3-TT collection batches use e.g. ``service_f3_1/1``. The
        # batch suffix distinguishes cases but is not part of the fault label.
        label_parts = label_dir.rsplit("_", 2)
        if (
            len(label_parts) == 3
            and label_parts[-1].isdigit()
            and label_parts[-2].startswith("f")
            and label_parts[-2][1:].isdigit()
        ):
            label_dir = "_".join(label_parts[:-1])
        root_service, injected_fault = label_dir.rsplit("_", 1)
        return root_service, injected_fault, int(name)

    parts = name.split("_")
    if len(parts) >= 4 and parts[0].startswith(("RE2", "RE3", "TORAI")):
        instance = int(parts[-1])
        injected_fault = parts[-2]
        root_service = "_".join(parts[1:-2])
        return root_service, injected_fault, instance
    if len(parts) >= 3:
        instance = int(parts[-1]) if parts[-1].isdigit() else 1
        injected_fault = parts[-2] if parts[-1].isdigit() else parts[-1]
        root_service = "_".join(parts[:-2] if parts[-1].isdigit() else parts[:-1])
        return root_service, injected_fault, instance
    raise ValueError(f"unexpected RCAEval case path for {system}: {case_path}")


def _flatten_metric_records(value) -> List[Dict[str, object]]:
    """Normalize common RCAEval ``metrics.json`` shapes into row dicts."""
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if not isinstance(value, dict):
        return []
    for key in ("metrics", "data", "records", "rows"):
        nested = value.get(key)
        if isinstance(nested, list):
            return [row for row in nested if isinstance(row, dict)]
    if "time" in value and isinstance(value["time"], list):
        length = len(value["time"])
        rows = []
        for index in range(length):
            row = {"time": value["time"][index]}
            for key, column in value.items():
                if key == "time":
                    continue
                if isinstance(column, list) and index < len(column):
                    row[key] = column[index]
            rows.append(row)
        return rows
    rows = []
    for service, metrics in value.items():
        if not isinstance(metrics, dict):
            continue
        for metric, series in metrics.items():
            if not isinstance(series, list):
                continue
            for index, point in enumerate(series):
                if isinstance(point, dict):
                    row = dict(point)
                    row.setdefault("service", service)
                    row.setdefault("metric", metric)
                else:
                    row = {
                        "time": index,
                        "service": service,
                        "metric": metric,
                        "value": point,
                    }
                rows.append(row)
    return rows


def _metric_record_items(row: Dict[str, object]) -> Iterable[Tuple[str, str, float, float]]:
    time_value = (
        row.get("time")
        if "time" in row
        else row.get("timestamp", row.get("ts", 0))
    )
    if "service" in row and "metric" in row and "value" in row:
        service = str(row.get("service", ""))
        metric = str(row.get("metric", ""))
        value = _finite(row.get("value"))
        if service and metric and value is not None:
            yield time_value, f"{service}_{metric}", service, value
        return
    for metric, raw_value in row.items():
        if metric in {"time", "timestamp", "ts"}:
            continue
        value = _finite(raw_value)
        if value is None:
            continue
        service, _family = split_metric_name(str(metric))
        if service:
            yield time_value, str(metric), service, value


def _read_json_metric_profiles(
    metrics_path: Path,
    topology: NetworkTopology,
    inject_time: int,
    normal_window: int,
    anomaly_window: int,
    min_anomaly_score: float,
    min_persistence: float,
) -> Tuple[List[KpiPoint], str, str]:
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"missing metrics.json in {metrics_path.parent}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid metrics.json in {metrics_path.parent}: {exc}") from exc

    normal: Dict[str, deque] = defaultdict(lambda: deque(maxlen=normal_window))
    anomalous: Dict[str, List[float]] = defaultdict(list)
    post_times: Dict[str, List[int]] = defaultdict(list)
    metric_service: Dict[str, str] = {}
    for row in _flatten_metric_records(payload):
        for time_value, metric, service, value in _metric_record_items(row):
            if service not in topology.elements:
                continue
            metric_service[metric] = service
            timestamp = int(float(time_value or 0))
            if timestamp >= inject_time:
                if len(anomalous[metric]) < anomaly_window:
                    anomalous[metric].append(value)
                    post_times[metric].append(timestamp)
            else:
                normal[metric].append(value)

    profiles = []
    baro_rank = []
    for metric, pre_values in normal.items():
        service = metric_service.get(metric, "")
        _service_from_name, family = split_metric_name(metric)
        if not family and "_" in metric:
            family = metric.rsplit("_", 1)[-1]
        if service not in topology.elements or not family:
            continue
        post_values = anomalous.get(metric, [])
        profile = _profile_metric(
            list(pre_values),
            post_values,
            post_times.get(metric, []),
            inject_time,
        )
        if profile is not None:
            profiles.append((profile["score"], metric, service, family, profile))
        baro_rank.append((
            _baro_score(list(pre_values), post_values),
            metric,
            service,
            family,
        ))

    selected = [
        entry for entry in profiles
        if entry[0] >= min_anomaly_score
        and entry[4]["persistence"] >= min_persistence
    ]
    if not selected and profiles:
        selected = [max(profiles)]
    kpis = [
        KpiPoint(
            ne_id=service,
            kpi=metric,
            baseline=profile["baseline"],
            value=profile["value"],
            t=int(profile["onset"]),
            domain=Domain.SERVICE,
            anomaly_score=round(float(score), 6),
            persistence=round(float(profile["persistence"]), 6),
            metric_family=family,
            direction=int(profile["direction"]),
        )
        for score, metric, service, family, profile
        in sorted(selected, reverse=True)
    ]
    valid_baro = [entry for entry in baro_rank if math.isfinite(entry[0])]
    if valid_baro:
        _score, _metric, baro_root, baro_family = max(
            valid_baro,
            key=lambda entry: entry[0],
        )
    else:
        baro_root, baro_family = "", ""
    return kpis, baro_root, baro_family


def _read_csv_metric_profiles(
    metrics_path: Path,
    topology: NetworkTopology,
    inject_time: int,
    normal_window: int,
    anomaly_window: int,
    min_anomaly_score: float,
    min_persistence: float,
) -> Tuple[List[KpiPoint], str, str]:
    header, normal, anomalous, post_times = _read_windows(
        metrics_path,
        inject_time,
        normal_window,
        anomaly_window,
    )
    return _build_metric_profiles(
        header,
        normal,
        anomalous,
        post_times,
        inject_time,
        topology,
        min_anomaly_score,
        min_persistence,
    )


def _iter_csv_rows(path: Path) -> Iterable[Dict[str, str]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def _first_present(row: Dict[str, str], names: Iterable[str], default: str = "") -> str:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return str(value)
    return default


def _resolve_service(value: str, topology: NetworkTopology) -> str:
    if value in topology.elements:
        return value
    lowered = value.lower()
    aliases = {
        "frontendservice": "frontend",
        "front-endservice": "front-end",
    }
    if lowered in aliases and aliases[lowered] in topology.elements:
        return aliases[lowered]
    for service in sorted(topology.elements, key=len, reverse=True):
        candidates = {
            service.lower(),
            service.lower().replace("-", ""),
        }
        if any(lowered.startswith(f"{candidate}_") for candidate in candidates):
            return service
    return ""


def _read_aggregate_lines(
    path: Path,
    source: str,
    topology: NetworkTopology,
    inject_time: int,
    normal_window: int,
    anomaly_window: int,
    limit: int = 32,
) -> List[LogLine]:
    """Convert compact RCAEval log/trace time series into evidence summaries."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return []
        resolved = {
            index: _resolve_service(name, topology)
            for index, name in enumerate(header[1:], start=1)
        }
        resolved = {index: service for index, service in resolved.items() if service}
        normal = {index: deque(maxlen=normal_window) for index in resolved}
        anomalous = {index: [] for index in resolved}
        post_times: List[int] = []
        for row in reader:
            if not row:
                continue
            raw_time = _finite(row[0])
            if raw_time is None:
                continue
            timestamp = int(raw_time)
            in_post = timestamp >= inject_time
            if in_post and len(post_times) >= anomaly_window:
                break
            if in_post:
                post_times.append(timestamp)
            for index in resolved:
                value = _finite(row[index]) if index < len(row) else None
                if value is None:
                    continue
                if in_post:
                    anomalous[index].append(value)
                else:
                    normal[index].append(value)

    profiles = []
    for index, pre_values in normal.items():
        profile = _profile_metric(
            list(pre_values),
            anomalous.get(index, []),
            post_times,
            inject_time,
        )
        if profile is None or profile["score"] < 3.0 or profile["persistence"] < 0.1:
            continue
        profiles.append((profile["score"], index, profile))

    lines = []
    for score, index, profile in sorted(profiles, reverse=True)[:limit]:
        family = (
            "latency" if source == "trace_latency"
            else "error" if source == "trace_error"
            else "log"
        )
        severity = "ERROR" if source == "trace_error" and profile["direction"] > 0 else "WARN"
        lines.append(LogLine(
            ne_id=resolved[index],
            template=(
                f"{source} anomaly family={family} signal={header[index]} "
                f"score={score:.3f} persistence={profile['persistence']:.3f}"
            ),
            severity=severity,
            t=int(profile["onset"]),
            domain=Domain.SERVICE,
        ))
    return lines


def _read_log_lines(
    case_path: Path,
    topology: NetworkTopology,
    inject_time: int,
) -> List[LogLine]:
    out: List[LogLine] = []
    for row in _iter_csv_rows(case_path / "logs.csv"):
        node = _resolve_service(_first_present(
            row,
            (
                "service", "service_name", "serviceName", "cmdb_id",
                "node", "pod", "container", "container_name",
            ),
        ), topology)
        if not node:
            continue
        severity = _first_present(row, ("severity", "level", "log_level"), "INFO")
        message = _first_present(
            row,
            ("message", "log", "content", "template", "body"),
            "log event",
        )
        timestamp = _first_present(row, ("timestamp", "ts", "time"), "0")
        relative = _relative_time(timestamp, inject_time)
        if relative < -300 or relative > 300:
            continue
        out.append(LogLine(
            ne_id=node,
            template=message,
            severity=severity.upper(),
            t=relative,
            domain=Domain.SERVICE,
        ))
        if len(out) >= 200:
            break
    return out


def _read_trace_lines(
    case_path: Path,
    topology: NetworkTopology,
    inject_time: int,
) -> List[LogLine]:
    out: List[LogLine] = []
    for row in _iter_csv_rows(case_path / "traces.csv"):
        node = _resolve_service(_first_present(
            row,
            (
                "service", "service_name", "serviceName", "cmdb_id",
                "node", "span_service",
            ),
        ), topology)
        if not node:
            continue
        status = _first_present(
            row,
            ("status", "status_code", "statusCode", "http_status", "error"),
            "OK",
        )
        operation = _first_present(
            row,
            ("operation", "operationName", "methodName", "span", "name"),
            "trace",
        )
        duration = _first_present(row, ("duration", "latency", "elapsed"), "")
        timestamp = _first_present(
            row,
            ("startTimeMillis", "timestamp", "ts", "time"),
            "0",
        )
        relative = _relative_time(timestamp, inject_time)
        if relative < -300 or relative > 300:
            continue
        try:
            status_ok = float(status) in {0.0, 200.0}
        except (TypeError, ValueError):
            status_ok = str(status).lower() == "ok"
        severity = "INFO" if status_ok else "ERROR"
        suffix = f" duration={duration}" if duration else ""
        out.append(LogLine(
            ne_id=node,
            template=f"trace {operation} status={status}{suffix}",
            severity=severity,
            t=relative,
            domain=Domain.SERVICE,
        ))
        if len(out) >= 200:
            break
    return out


def _multi_source_root(kpis: List[KpiPoint], logs: List[LogLine]) -> Tuple[str, str]:
    scores: Dict[str, float] = defaultdict(float)
    families: Dict[str, Counter] = defaultdict(Counter)
    for point in kpis:
        scores[point.ne_id] += point.anomaly_score * (0.5 + 0.5 * point.persistence)
        if point.metric_family:
            families[point.ne_id][point.metric_family] += 1
    for line in logs:
        if line.severity.upper() in {"ERROR", "WARN", "WARNING"}:
            scores[line.ne_id] += 2.0 if line.severity.upper() == "ERROR" else 1.0
            text = line.template.lower()
            if "latency" in text or "timeout" in text or "delay" in text:
                families[line.ne_id]["latency"] += 1
            elif "disk" in text:
                families[line.ne_id]["diskio"] += 1
            elif "cpu" in text:
                families[line.ne_id]["cpu"] += 1
            elif "mem" in text or "memory" in text:
                families[line.ne_id]["mem"] += 1
    if not scores:
        return "", ""
    root, _score = max(scores.items(), key=lambda item: item[1])
    fault = families[root].most_common(1)[0][0] if families[root] else ""
    return root, fault


def load_multisource_case(
    case_dir: RCAEvalPath,
    system: str,
    normal_window: int = 300,
    anomaly_window: int = 300,
    min_anomaly_score: float = 3.0,
    min_persistence: float = 0.10,
) -> RCAEvalCase:
    case_path = Path(case_dir)
    inject_time = _read_inject_time(case_path)
    root_service, injected_fault, instance = _case_identity(case_path, system)
    topology = build_rcaeval_topology(system)
    if root_service not in topology.elements:
        raise ValueError(
            f"RCAEval root '{root_service}' from {case_path} is outside "
            f"topology for {system}"
        )
    metrics_json = case_path / "metrics.json"
    simple_metrics = case_path / "simple_metrics.csv"
    if metrics_json.is_file():
        kpis, baro_root, baro_family = _read_json_metric_profiles(
            metrics_json,
            topology,
            inject_time,
            normal_window,
            anomaly_window,
            min_anomaly_score,
            min_persistence,
        )
        metric_source = metrics_json.name
    elif simple_metrics.is_file():
        kpis, baro_root, baro_family = _read_csv_metric_profiles(
            simple_metrics,
            topology,
            inject_time,
            normal_window,
            anomaly_window,
            min_anomaly_score,
            min_persistence,
        )
        metric_source = simple_metrics.name
    else:
        raise ValueError(
            f"missing normalized metrics.json or simple_metrics.csv in {case_path}"
        )

    if (case_path / "logts.csv").is_file():
        logs = _read_aggregate_lines(
            case_path / "logts.csv",
            "log",
            topology,
            inject_time,
            normal_window,
            anomaly_window,
        )
    else:
        logs = _read_log_lines(case_path, topology, inject_time)
    trace_aggregates = [
        ("tracets_err.csv", "trace_error"),
        ("tracets_lat.csv", "trace_latency"),
    ]
    available_trace_aggregates = [
        (case_path / filename, source)
        for filename, source in trace_aggregates
        if (case_path / filename).is_file()
    ]
    if available_trace_aggregates:
        for path, source in available_trace_aggregates:
            logs.extend(_read_aggregate_lines(
                path,
                source,
                topology,
                inject_time,
                normal_window,
                anomaly_window,
            ))
    else:
        logs.extend(_read_trace_lines(case_path, topology, inject_time))
    multi_root, multi_family = _multi_source_root(kpis, logs)
    truth_fault = _truth_fault_class(injected_fault)
    case_name = (
        f"{case_path.parent.name}-{case_path.name}"
        if case_path.name.isdigit()
        else case_path.name
    )
    case_id = f"RCAEval-{system}-{case_name}"
    if system.startswith("RE2"):
        split = "calibration" if instance == 1 else "test"
    else:
        digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()
        split = "calibration" if int(digest[:2], 16) % 3 == 0 else "test"
    incident = Incident(
        incident_id=case_id,
        title=f"RCAEval {system} multi-source failure {instance}",
        topology=topology,
        kpis=kpis,
        logs=logs,
        ground_truth_root=root_service,
        ground_truth_roots=[root_service],
        ground_truth_fault_class=truth_fault,
        meta={
            "dataset": f"RCAEval-{system}",
            "rcaeval_system": system,
            "profile_verification": True,
            "multi_source": True,
            "normal_window": normal_window,
            "anomaly_window": anomaly_window,
            "inject_time": inject_time,
            "metric_source": metric_source,
            "logs_csv": (case_path / "logs.csv").is_file(),
            "traces_csv": (case_path / "traces.csv").is_file(),
            "log_aggregate": (case_path / "logts.csv").is_file(),
            "trace_aggregates": [path.name for path, _source in available_trace_aggregates],
        },
    )
    return RCAEvalCase(
        case_id=case_id,
        split=split,
        tags=["public", "RCAEval", system, injected_fault, "multi_source"],
        incident=incident,
        baro_root=baro_root,
        baro_fault_class=baro_family,
        multi_source_baro_root=multi_root,
        multi_source_baro_fault_class=multi_family,
    )


def load_re1_dataset(
    root: RCAEvalPath,
    systems: Optional[Iterable[str]] = None,
    normal_window: int = 300,
    anomaly_window: int = 300,
) -> List[RCAEvalCase]:
    dataset_root = Path(root)
    requested = list(systems or [])
    if not requested:
        if dataset_root.name in {"RE1-OB", "RE1-SS", "RE1-TT"}:
            requested = [dataset_root.name]
        else:
            requested = [
                system for system in ("RE1-OB", "RE1-SS", "RE1-TT")
                if (dataset_root / system).is_dir()
            ] or ["RE1-OB"]
    cases: List[RCAEvalCase] = []
    missing = []
    for system in requested:
        system_root = (
            dataset_root if dataset_root.name == system
            else dataset_root / system
        )
        case_dirs = sorted(
            path for path in system_root.glob("*/*")
            if (path / "data.csv").is_file()
            or (path / "simple_data.csv").is_file()
        )
        if not case_dirs:
            missing.append(system)
            continue
        cases.extend(
            load_re1_case(
                path,
                system=system,
                normal_window=normal_window,
                anomaly_window=anomaly_window,
            )
            for path in case_dirs
        )
    if not cases:
        raise ValueError(
            f"no RCAEval RE1 cases found under {dataset_root} "
            f"for systems: {', '.join(requested)}"
        )
    if missing:
        raise ValueError(
            f"missing RCAEval RE1 system(s) under {dataset_root}: "
            + ", ".join(missing)
        )
    return cases


def load_re1_ob_dataset(
    root: RCAEvalPath,
    normal_window: int = 300,
    anomaly_window: int = 300,
) -> List[RCAEvalCase]:
    return load_re1_dataset(
        root,
        systems=["RE1-OB"],
        normal_window=normal_window,
        anomaly_window=anomaly_window,
    )


def load_rcaeval_dataset(
    root: RCAEvalPath,
    systems: Optional[Iterable[str]] = None,
    normal_window: int = 300,
    anomaly_window: int = 300,
) -> List[RCAEvalCase]:
    dataset_root = Path(root)
    requested = list(systems or [])
    known_systems = (
        "RE1-OB", "RE1-SS", "RE1-TT",
        "RE2-OB", "RE2-SS", "RE2-TT",
        "RE3-OB", "RE3-SS", "RE3-TT",
    )
    if not requested:
        if dataset_root.name in known_systems:
            requested = [dataset_root.name]
        else:
            requested = [
                system for system in known_systems
                if (dataset_root / system).is_dir()
            ] or ["RE1-OB"]

    cases: List[RCAEvalCase] = []
    missing = []
    re1_systems = [system for system in requested if system.startswith("RE1")]
    if re1_systems:
        cases.extend(
            load_re1_dataset(
                dataset_root,
                systems=re1_systems,
                normal_window=normal_window,
                anomaly_window=anomaly_window,
            )
        )
    for system in [value for value in requested if not value.startswith("RE1")]:
        system_root = (
            dataset_root if dataset_root.name == system
            else dataset_root / system
        )
        candidates = [*system_root.glob("*"), *system_root.glob("*/*")]
        case_dirs = sorted({
            path for path in candidates
            if path.is_dir()
            and (
                (path / "metrics.json").is_file()
                or (path / "simple_metrics.csv").is_file()
            )
        })
        if not case_dirs:
            missing.append(system)
            continue
        cases.extend(
            load_multisource_case(
                path,
                system=system,
                normal_window=normal_window,
                anomaly_window=anomaly_window,
            )
            for path in case_dirs
        )
    if missing:
        raise ValueError(
            f"missing RCAEval system(s) under {dataset_root}: "
            + ", ".join(missing)
        )
    if not cases:
        raise ValueError(
            f"no RCAEval cases found under {dataset_root} "
            f"for systems: {', '.join(requested)}"
        )
    return cases


def baro_prediction_records(
    cases: Iterable[RCAEvalCase],
    method: str = "baro_public",
) -> List[Dict[str, object]]:
    use_multi_source = "multi_source" in method
    return [
        {
            "case_id": case.case_id,
            "method": method,
            "root": (
                case.multi_source_baro_root if use_multi_source
                else case.baro_root
            ),
            "roots": [
                case.multi_source_baro_root if use_multi_source
                else case.baro_root
            ] if (
                case.multi_source_baro_root if use_multi_source
                else case.baro_root
            ) else [],
            "fault_class": (
                case.multi_source_baro_fault_class if use_multi_source
                else case.baro_fault_class
            ),
            "accepted": bool(
                case.multi_source_baro_root if use_multi_source
                else case.baro_root
            ),
        }
        for case in cases
    ]
