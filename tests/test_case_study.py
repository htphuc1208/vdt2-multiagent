import json
from pathlib import Path

import pytest

from telco_marco.data.case_study import (
    CaseStudyValidationError,
    validate_public_case_study,
)


def _valid_case_study():
    return {
        "case_study_id": "TELCO-CS-001",
        "redaction": {
            "anonymous": True,
            "raw_data_committed": False,
            "method": "names replaced with stable aliases; values bucketed",
        },
        "timeline": [
            {
                "time": "T+00m",
                "event": "Major alarm storm opened",
                "evidence_refs": ["EV-001"],
            },
            {
                "time": "T+18m",
                "event": "Operator confirmed recovery",
                "evidence_refs": ["EV-002"],
            },
        ],
        "topology": {
            "nodes": [
                {"id": "ANON-CORE-1", "domain": "core", "role": "gateway"},
                {"id": "ANON-RAN-7", "domain": "ran", "role": "site"},
            ],
            "edges": [
                {"from": "ANON-RAN-7", "to": "ANON-CORE-1", "type": "depends_on"}
            ],
        },
        "telemetry": [
            {
                "id": "EV-001",
                "type": "alarm",
                "node": "ANON-CORE-1",
                "time": "T+00m",
                "value_summary": "severity bucket P1, count bucket 20-50",
                "redacted": True,
            },
            {
                "id": "EV-002",
                "type": "kpi",
                "node": "ANON-RAN-7",
                "time": "T+18m",
                "value_summary": "availability returned to normal bucket",
                "redacted": True,
            },
        ],
        "verdict": {
            "root_top1": "ANON-CORE-1",
            "root_top3": ["ANON-CORE-1", "ANON-RAN-7"],
            "fault_class": "control_plane_degradation",
            "accepted": True,
            "evidence_refs": ["EV-001", "EV-002"],
        },
        "operator_outcome": {
            "resolution_confirmed": True,
            "sop_or_hitl_outcome": "read-only validation and handoff completed",
        },
        "bounded_metrics": {
            "root_top1_correct": True,
            "root_top3_contains": True,
            "evidence_validity": True,
            "telemetry_request_usefulness": True,
        },
    }


def test_public_case_study_validator_accepts_redacted_artifact():
    summary = validate_public_case_study(_valid_case_study())

    assert summary["case_study_id"] == "TELCO-CS-001"
    assert summary["timeline_events"] == 2
    assert summary["telemetry_items"] == 2
    assert summary["public_redaction_passed"] is True


def test_public_case_study_validator_rejects_dangling_evidence_ref():
    payload = _valid_case_study()
    payload["verdict"]["evidence_refs"] = ["EV-MISSING"]

    with pytest.raises(CaseStudyValidationError, match="unknown evidence ref"):
        validate_public_case_study(payload)


@pytest.mark.parametrize(
    "leak",
    ["10.1.2.3", "noc@example.com", "123456789012345", "customer name"],
)
def test_public_case_study_validator_rejects_common_public_leaks(leak):
    payload = _valid_case_study()
    payload["telemetry"][0]["value_summary"] = leak

    with pytest.raises(CaseStudyValidationError):
        validate_public_case_study(payload)


def test_case_study_fixture_round_trips_as_json(tmp_path):
    path = tmp_path / "case.json"
    path.write_text(json.dumps(_valid_case_study()), encoding="utf-8")

    summary = validate_public_case_study(json.loads(path.read_text()))
    assert summary["resolution_confirmed"] is True


def test_public_real_incident_artifact_validates():
    path = Path("artifacts/telco-case-study.rogers-2022.json")
    summary = validate_public_case_study(json.loads(path.read_text()))

    assert summary["case_study_id"] == "TELCO-CS-ROGERS-2022-07-08"
    assert summary["case_kind"] == "public_real_incident"
    assert summary["evaluation_mode"] == "retrospective_public_evidence"
    assert summary["source_count"] >= 1
    assert summary["accepted"] is False
    assert summary["resolution_confirmed"] is True
    assert summary["public_redaction_passed"] is True


def test_public_real_incident_rejects_unknown_source_ref():
    path = Path("artifacts/telco-case-study.rogers-2022.json")
    payload = json.loads(path.read_text())
    payload["timeline"][0]["source_refs"] = ["SRC-MISSING"]

    with pytest.raises(CaseStudyValidationError, match="unknown source ref"):
        validate_public_case_study(payload)
