"""Adapter for public RCAEval RE1 metric-only datasets.

RCAEval stores one failure case as:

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

Supported public slices:
  * RE1-OB: Online Boutique (raw compact metric CSV).
  * RE1-SS: Sock Shop (uses RCAEval's normalized simple_data.csv).
  * RE1-TT: Train Ticket (uses RCAEval's normalized simple_data.csv).
"""
from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

from telco_marco.core.schemas import Domain
from telco_marco.data.generator import Incident, KpiPoint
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
    if system == "RE1-OB":
        return build_online_boutique_topology()
    if system == "RE1-SS":
        return build_sock_shop_topology()
    if system == "RE1-TT":
        return build_train_ticket_topology()
    raise ValueError(f"unsupported RCAEval RE1 system: {system}")


_METRIC_SUFFIXES = (
    ("_latency-90", "latency"),
    ("_latency-50", "latency"),
    ("_latency", "latency"),
    ("_diskio", "diskio"),
    ("_workload", "workload"),
    ("_error", "error"),
    ("_cpu", "cpu"),
    ("_mem", "mem"),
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
            # Official RCAEval preprocessing converts bytes to MB before
            # RobustScaler. This matters when the IQR is zero because sklearn
            # falls back to a scale of 1 in the transformed unit.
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
    # Keep at least the strongest profile so a low-amplitude case is explicit
    # rather than silently converted into a zero-signal incident.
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
    if valid_baro:
        # key-only max preserves the first metric on score ties, matching
        # Python's stable sort used by RCAEval's reference BARO code.
        _, _, baro_root, baro_family = max(
            valid_baro, key=lambda entry: entry[0]
        )
    else:
        baro_root, baro_family = "", ""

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


def baro_prediction_records(
    cases: Iterable[RCAEvalCase],
    method: str = "baro_public",
) -> List[Dict[str, object]]:
    return [
        {
            "case_id": case.case_id,
            "method": method,
            "root": case.baro_root,
            "roots": [case.baro_root] if case.baro_root else [],
            "fault_class": case.baro_fault_class,
            "accepted": bool(case.baro_root),
        }
        for case in cases
    ]
