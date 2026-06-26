import csv
import json

from telco_marco.benchmark import (
    _inference_view,
    incident_to_payload,
    load_benchmark_jsonl,
    run_dataset_benchmark,
    write_benchmark_jsonl,
)
from telco_marco.agents.perception import run_perception
from telco_marco.agents.reasoning import CausalAnalystAgent
from telco_marco.core.blackboard import Blackboard
from telco_marco.core.tacg import build_tacg_from_incident
from telco_marco.core.schemas import Domain
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.data.generator import Incident, KpiPoint
from telco_marco.data.rcaeval import (
    _baro_score,
    baro_prediction_records,
    build_online_boutique_topology,
    build_sock_shop_topology,
    build_train_ticket_topology,
    load_re1_case,
    load_re1_dataset,
    load_re1_ob_case,
)
from telco_marco.benchmark import BenchmarkCase
from telco_marco.llm.backend import MockLLM


def _write_re1_ob_case(root):
    case_dir = root / "adservice_cpu" / "3"
    case_dir.mkdir(parents=True)
    (case_dir / "inject_time.txt").write_text("30\n")

    rows = []
    for t in range(60):
        post = t >= 30
        rows.append({
            "time": t,
            "time.1": t,
            # True p90-like root signal. Pre/post are non-constant so BARO
            # keeps the channel after its variance filters.
            "adservice_cpu": (50.0 if post else 10.0) + (t % 3) * 0.1,
            # Deliberately huge ignored median-latency signal. If the adapter
            # accidentally keeps *_latency-50, both profile ranking and BARO
            # compatibility can flip to the wrong service.
            "currencyservice_latency-50": 9999.0 if post else 1.0,
            "currencyservice_cpu": 20.0 + (t % 5) * 0.01,
        })

    with (case_dir / "data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return case_dir


def _write_re1_ss_case(root):
    case_dir = root / "RE1-SS" / "catalogue_cpu" / "3"
    case_dir.mkdir(parents=True)
    (case_dir / "inject_time.txt").write_text("30\n")

    rows = []
    for t in range(60):
        post = t >= 30
        rows.append({
            "time": t,
            "catalogue_cpu": (80.0 if post else 10.0) + (t % 3) * 0.1,
            "catalogue_latency-50": 9999.0 if post else 1.0,
            "front-end_cpu": 20.0 + (t % 5) * 0.01,
            "front-end_latency-90": (12.0 if post else 10.0) + (t % 2) * 0.1,
            "catalogue-db_mem": 5.0 + (t % 2) * 0.1,
        })

    with (case_dir / "simple_data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Keep a raw CSV placeholder too; the loader should prefer simple_data for
    # RE1-SS when both are present.
    with (case_dir / "data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "wrong_cpu"])
        writer.writeheader()
        writer.writerows({"time": t, "wrong_cpu": 1.0} for t in range(60))
    return case_dir


def _write_re1_tt_case(root):
    case_dir = root / "RE1-TT" / "ts-travel-service_cpu" / "3"
    case_dir.mkdir(parents=True)
    (case_dir / "inject_time.txt").write_text("30\n")

    rows = []
    for t in range(60):
        post = t >= 30
        rows.append({
            "time": t,
            "ts-route-service_cpu": 10.0 + (t % 5) * 0.01,
            "ts-train-service_cpu": 10.0 + (t % 7) * 0.01,
            "ts-travel-service_cpu": (90.0 if post else 10.0) + (t % 3) * 0.1,
            "ts-travel-service_latency-50": 9999.0 if post else 1.0,
            "ts-ui-dashboard_latency-90": (12.0 if post else 10.0) + (t % 2) * 0.1,
            "ts-travel-mongo_mem": 5.0 + (t % 2) * 0.1,
        })

    with (case_dir / "simple_data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (case_dir / "data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "wrong_cpu"])
        writer.writeheader()
        writer.writerows({"time": t, "wrong_cpu": 1.0} for t in range(60))
    return case_dir


def test_rcaeval_import_ignores_median_latency_and_preserves_profile_fields(tmp_path):
    case = load_re1_ob_case(
        _write_re1_ob_case(tmp_path),
        normal_window=30,
        anomaly_window=30,
    )

    assert case.case_id == "RCAEval-RE1-OB-adservice_cpu-3"
    assert case.split == "test"
    assert case.baro_root == "adservice"
    assert case.baro_fault_class == "cpu"
    assert case.incident.ground_truth_roots == ["adservice"]
    assert case.incident.ground_truth_fault_class == "cpu"
    assert case.incident.kpis
    assert all("latency-50" not in point.kpi for point in case.incident.kpis)
    strongest = case.incident.kpis[0]
    assert strongest.ne_id == "adservice"
    assert strongest.metric_family == "cpu"
    assert strongest.anomaly_score >= 3.0
    assert strongest.persistence >= 0.10


def test_rcaeval_sock_shop_uses_simple_data_and_topology(tmp_path):
    case = load_re1_case(
        _write_re1_ss_case(tmp_path),
        system="RE1-SS",
        normal_window=30,
        anomaly_window=30,
    )

    assert case.case_id == "RCAEval-RE1-SS-catalogue_cpu-3"
    assert case.incident.meta["metric_csv"] == "simple_data.csv"
    assert case.incident.ground_truth_roots == ["catalogue"]
    assert case.incident.ground_truth_fault_class == "cpu"
    assert case.baro_root == "catalogue"
    assert case.baro_fault_class == "cpu"
    assert "front-end" in case.incident.topology.downstream("catalogue")
    assert all("latency-50" not in point.kpi for point in case.incident.kpis)


def test_rcaeval_train_ticket_uses_simple_data_and_topology(tmp_path):
    case = load_re1_case(
        _write_re1_tt_case(tmp_path),
        system="RE1-TT",
        normal_window=30,
        anomaly_window=30,
    )

    assert case.case_id == "RCAEval-RE1-TT-ts-travel-service_cpu-3"
    assert case.incident.meta["metric_csv"] == "simple_data.csv"
    assert case.incident.ground_truth_roots == ["ts-travel-service"]
    assert case.incident.ground_truth_fault_class == "cpu"
    assert case.baro_root == "ts-travel-service"
    assert case.baro_fault_class == "cpu"
    assert "ts-ui-dashboard" in case.incident.topology.downstream(
        "ts-travel-service"
    )
    assert "ts-travel-mongo" in case.incident.topology.upstream(
        "ts-travel-service"
    )
    assert all("latency-50" not in point.kpi for point in case.incident.kpis)


def test_rcaeval_dataset_loader_can_import_multiple_re1_systems(tmp_path):
    ob_case = _write_re1_ob_case(tmp_path / "RE1-OB")
    _write_re1_ss_case(tmp_path)
    _write_re1_tt_case(tmp_path)

    cases = load_re1_dataset(
        tmp_path,
        systems=["RE1-OB", "RE1-SS", "RE1-TT"],
        normal_window=30,
        anomaly_window=30,
    )

    assert {case.incident.meta["rcaeval_system"] for case in cases} == {
        "RE1-OB",
        "RE1-SS",
        "RE1-TT",
    }
    assert {
        "RCAEval-RE1-OB-adservice_cpu-3",
        "RCAEval-RE1-SS-catalogue_cpu-3",
        "RCAEval-RE1-TT-ts-travel-service_cpu-3",
    } == {case.case_id for case in cases}
    assert ob_case.is_dir()


def test_sock_shop_topology_contains_expected_dependency_paths():
    topology = build_sock_shop_topology()

    assert "front-end" in topology.downstream("catalogue")
    assert "front-end" in topology.downstream("carts-db")
    assert "orders" in topology.downstream("payment")
    assert "shipping" in topology.downstream("rabbitmq")


def test_train_ticket_topology_contains_expected_dependency_paths():
    topology = build_train_ticket_topology()

    assert "ts-ui-dashboard" in topology.downstream("ts-auth-service")
    assert "ts-ui-dashboard" in topology.downstream("ts-travel-service")
    assert "ts-preserve-service" in topology.downstream("ts-route-service")
    assert "ts-travel-service" in topology.downstream("ts-train-mongo")
    assert "ts-travel-mongo" in topology.upstream("ts-travel-service")


def test_baro_near_constant_iqr_matches_sklearn_unit_scale_fallback():
    pre = [1.0 + (index % 2) * 1e-15 for index in range(40)]
    post = [2.0 + (index % 2) * 1e-15 for index in range(40)]

    score = _baro_score(pre, post)

    assert 0.99 < score < 1.01


def test_metric_only_profile_ranks_root_but_abstains_from_automation(tmp_path):
    case = load_re1_ob_case(
        _write_re1_ob_case(tmp_path),
        normal_window=30,
        anomaly_window=30,
    )

    result = EDGAROrchestrator(
        llm_backend=MockLLM(),
        max_iterations=1,
    ).run(_inference_view(case.incident))

    assert result.verdict is not None
    assert result.verdict.chosen_hypothesis_id is not None
    chosen = result.blackboard.hypotheses[result.verdict.chosen_hypothesis_id]
    assert chosen.root_node == "adservice"
    assert chosen.fault_class == "cpu"
    assert chosen.verification_details["profile_based"] is True
    assert result.verdict.accepted is False
    assert "independent alarm/log" in result.verdict.reason
    assert result.blackboard.plan is None
    assert result.blackboard.validation is None


def test_causal_profile_seed_prefers_supported_upstream_root():
    topology = build_online_boutique_topology()
    incident = Incident(
        incident_id="profile-causal-seed",
        title="downstream latency is louder than upstream root",
        topology=topology,
        kpis=[
            KpiPoint(
                ne_id="productcatalogservice",
                kpi="productcatalogservice_latency-90",
                baseline=10.0,
                value=20.0,
                t=0,
                domain=Domain.SERVICE,
                anomaly_score=5.0,
                persistence=0.8,
                metric_family="latency",
                direction=1,
            ),
            KpiPoint(
                ne_id="checkoutservice",
                kpi="checkoutservice_latency-90",
                baseline=10.0,
                value=60.0,
                t=1,
                domain=Domain.SERVICE,
                anomaly_score=20.0,
                persistence=0.8,
                metric_family="latency",
                direction=1,
            ),
        ],
        meta={"profile_verification": True},
    )
    bb = Blackboard(incident_id=incident.incident_id)
    run_perception(bb, incident)
    bb.tacg = build_tacg_from_incident(incident)

    candidates = CausalAnalystAgent().analyze(bb)

    assert candidates.index("productcatalogservice") < candidates.index(
        "checkoutservice"
    )


def test_rcaeval_jsonl_and_all_split_baro_predictions_are_case_aligned(tmp_path):
    case = load_re1_ob_case(
        _write_re1_ob_case(tmp_path),
        normal_window=30,
        anomaly_window=30,
    )
    dataset_path = write_benchmark_jsonl(
        [
            BenchmarkCase(
                case_id=case.case_id,
                split="test",
                source="RCAEval-RE1-OB",
                tags=case.tags,
                incident=case.incident,
            )
        ],
        tmp_path / "dataset.jsonl",
    )
    predictions = tmp_path / "baro.jsonl"
    predictions.write_text(
        "\n".join(json.dumps(row) for row in baro_prediction_records([case]))
        + "\n"
    )

    dataset = load_benchmark_jsonl(dataset_path)
    view = _inference_view(dataset.cases[0].incident)
    assert view.ground_truth_root == ""
    assert view.ground_truth_roots == []
    assert view.ground_truth_fault_class == ""

    artifact = run_dataset_benchmark(
        dataset_path,
        split="test",
        prediction_paths=[predictions],
        backend=MockLLM(),
        bootstrap_samples=5,
    )

    assert artifact["metrics"]["baro_public"]["diagnostic_root_accuracy"] == 1.0
    assert artifact["metrics"]["telco_marco"]["diagnostic_root_accuracy"] == 1.0
    assert artifact["metrics"]["telco_marco"]["automation_coverage"] == 0.0
    assert artifact["protocol"]["external_prediction_files"][0]["sha256"]
    assert artifact["dataset"]["source_counts"] == {"RCAEval-RE1-OB": 1}
