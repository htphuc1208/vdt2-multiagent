import json
from pathlib import Path

import pytest

from telco_marco.core.blackboard import Blackboard
from telco_marco.core.orchestrator import EDGAROrchestrator
from telco_marco.core.schemas import Hypothesis, Verdict
from telco_marco.data.knowledge import (
    KnowledgeBase,
    KnowledgeDataError,
    SOP,
    SOP_LIBRARY,
    TICKET_LIBRARY,
    Ticket,
    build_knowledge_index,
    evaluate_retrieval,
    load_knowledge_file,
    redact_for_embedding,
)
from telco_marco.data.generator import NOC_SCENARIO_TEMPLATES


class FakeEmbedding:
    model = "fake-embedding-v1"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("endpoint unavailable")
        keywords = ("dns", "power", "transport", "cell", "config", "signal")
        return [
            [float(keyword in text.lower()) for keyword in keywords] + [1.0]
            for text in texts
        ]


def test_redaction_covers_noc_identifiers_and_remote_payload(tmp_path):
    raw = (
        "CORE-DNS1 at 10.2.3.4 customer ACME IMSI 452010123456789 "
        "owner noc@example.com https://internal/ticket/1"
    )
    redacted = redact_for_embedding(raw)
    for secret in ("CORE-DNS1", "10.2.3.4", "ACME", "452010123456789",
                   "noc@example.com", "https://internal"):
        assert secret not in redacted

    ticket_file = tmp_path / "tickets.jsonl"
    ticket_file.write_text(json.dumps({
        "id": "TKT-X", "fault_class": "dns_resolution_failure",
        "signature": raw, "root_node_type": "DNS",
        "resolution": "failed over resolver",
        "comments": "raw secret comment must never leave",
    }) + "\n", encoding="utf-8")
    tickets = load_knowledge_file(str(ticket_file), "ticket")
    backend = FakeEmbedding()
    build_knowledge_index(
        str(tmp_path / "knowledge.sqlite"), [], tickets, backend,
    )
    outbound = " ".join(text for call in backend.calls for text in call)
    assert "raw secret comment" not in outbound
    assert "452010123456789" not in outbound
    assert "CORE-DNS1" not in outbound


def test_jsonl_validation_and_duplicate_ids(tmp_path):
    malformed = tmp_path / "bad.jsonl"
    malformed.write_text('{"id": "missing-fields"}\n', encoding="utf-8")
    with pytest.raises(KnowledgeDataError, match="missing required fields"):
        load_knowledge_file(str(malformed), "sop")

    duplicate = tmp_path / "duplicate.json"
    row = {
        "id": "SOP-X", "fault_class": "x", "title": "x",
        "preconditions": ["signal"],
        "steps": [{"description": "inspect", "risk": 0.0, "operator_note": "n/a"}],
    }
    duplicate.write_text(json.dumps([row, row]), encoding="utf-8")
    with pytest.raises(KnowledgeDataError, match="duplicate"):
        load_knowledge_file(str(duplicate), "sop")


def test_hybrid_index_incremental_reuse_and_query_cache(tmp_path):
    path = tmp_path / "knowledge.sqlite"
    builder = FakeEmbedding()
    first = build_knowledge_index(str(path), SOP_LIBRARY, TICKET_LIBRARY, builder)
    assert first["embedded"] == len(SOP_LIBRARY) + len(TICKET_LIBRARY)

    second_builder = FakeEmbedding()
    second = build_knowledge_index(
        str(path), SOP_LIBRARY, TICKET_LIBRARY, second_builder, incremental=True,
    )
    assert second["embedded"] == 0
    assert second["reused"] == len(SOP_LIBRARY) + len(TICKET_LIBRARY)

    query_backend = FakeEmbedding()
    kb = KnowledgeBase(index_path=str(path), embedding_backend=query_backend)
    first_hits = kb.search_sops("resolver timeout and DNS service discovery", k=3)
    second_hits = kb.search_sops("resolver timeout and DNS service discovery", k=3)
    assert kb.index_mode == "hybrid"
    assert first_hits[0].document.id == "SOP-CORE-03"
    assert [hit.document.id for hit in first_hits] == [hit.document.id for hit in second_hits]
    assert len(query_backend.calls) == 1
    assert kb.audits[-1].mode == "hybrid"
    assert kb.audits[-1].candidates[0].dense_rank is not None


def test_failed_rebuild_preserves_index_and_query_failure_falls_back(tmp_path):
    path = tmp_path / "knowledge.sqlite"
    build_knowledge_index(str(path), SOP_LIBRARY, TICKET_LIBRARY, FakeEmbedding())
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match="endpoint unavailable"):
        build_knowledge_index(
            str(path), SOP_LIBRARY,
            TICKET_LIBRARY + [Ticket("NEW", "x", "new symptom", "NF", "fixed")],
            FakeEmbedding(fail=True), incremental=False,
        )
    assert path.read_bytes() == original

    kb = KnowledgeBase(index_path=str(path), embedding_backend=FakeEmbedding(fail=True))
    hits = kb.search_sops("DNS resolver timeout", k=3)
    assert hits[0].document.id == "SOP-CORE-03"
    assert kb.audits[-1].mode == "bm25-index"
    assert "query embedding failed" in kb.audits[-1].fallback_reason


def test_lifecycle_filters_and_wrong_fault_hint_do_not_hide_match():
    approved = SOP("SOP-DNS", "dns_resolution_failure", "DNS recovery",
                   ["resolver timeout"], [("inspect resolver", 0.0, "n/a")])
    draft = SOP("SOP-DRAFT", "dns_resolution_failure", "DNS draft",
                ["resolver timeout"], [("restart", 0.4, "restore note")], status="draft")
    expired = SOP("SOP-OLD", "dns_resolution_failure", "DNS old",
                  ["resolver timeout"], [("inspect", 0.0, "n/a")],
                  valid_until="2000-01-01T00:00:00Z")
    open_ticket = Ticket("T-OPEN", "dns_resolution_failure", "resolver timeout",
                         "DNS", "pending", status="open")
    kb = KnowledgeBase(sops=[draft, expired, approved], tickets=[open_ticket])
    hits = kb.search_sops("resolver timeout", fault_class="power_outage", k=3)
    assert [hit.document.id for hit in hits] == ["SOP-DNS"]
    assert kb.search_tickets("resolver timeout", k=3) == []


def test_sop_reranker_rejects_hallucinated_ids_and_has_deterministic_fallback():
    class HallucinatingReranker:
        def complete(self, *_args, **_kwargs):
            return json.dumps({"ordered_ids": ["SOP-INVENTED"]})

    kb = KnowledgeBase()
    hits = kb.search_sops("service failure recovery check", k=3)
    assert len(hits) >= 2
    bb = Blackboard(incident_id="INC-RAG")
    hypothesis = Hypothesis(
        root_node="CORE-DNS1", fault_class="dns_resolution_failure",
        statement="DNS resolver timeout", source_agent="test",
    )
    bb.add_hypothesis(hypothesis)
    bb.verdict = Verdict(
        chosen_hypothesis_id=hypothesis.id,
        confidence=0.95,
        margin=0.4,
        accepted=True,
        reason="test conclusive triage",
    )
    bb.triage_status = "conclusive_triage"
    EDGAROrchestrator(
        kb=kb,
        llm_backend=HallucinatingReranker(),
        enable_sop_reranker=True,
    )._recommend_sops(bb)
    assert bb.sop_recommendations[0]["sop_id"] != "SOP-INVENTED"
    assert bb.sop_recommendations[0]["sop_id"] in {sop.id for sop in SOP_LIBRARY}
    assert not kb.audits[-1].reranked
    assert "deterministic order retained" in kb.audits[-1].reranker_reason


def test_builtin_retrieval_qrels_recall_at_three(tmp_path):
    sop_ids = {
        "transport_link_failure": "SOP-TRN-01", "cell_outage": "SOP-RAN-01",
        "core_nf_overload": "SOP-CORE-01", "prb_congestion": "SOP-RAN-02",
        "fibre_cut": "SOP-TRN-02", "power_outage": "SOP-PWR-01",
        "config_error": "SOP-CFG-01", "s1_ng_signalling_failure": "SOP-CORE-02",
        "dns_resolution_failure": "SOP-CORE-03",
    }
    ticket_ids = {
        "transport_link_failure": ["TKT-9001", "TKT-9005"],
        "cell_outage": ["TKT-9002"], "core_nf_overload": ["TKT-9003"],
        "prb_congestion": ["TKT-9004"], "fibre_cut": ["TKT-9006"],
        "power_outage": ["TKT-9007"], "config_error": ["TKT-9008"],
        "s1_ng_signalling_failure": ["TKT-9009"],
        "dns_resolution_failure": ["TKT-9010"],
    }
    rows = []
    for fault_class, template in NOC_SCENARIO_TEMPLATES.items():
        query = " ".join(
            [alarm for alarm, _ in template["root_alarms"]]
            + template["root_logs"]
            + [kpi for kpi, _, _ in template["root_kpis"]]
        )
        rows.extend([
            {"query_id": f"{fault_class}-sop", "kind": "sop", "query": query,
             "fault_class": fault_class, "expected_ids": [sop_ids[fault_class]]},
            {"query_id": f"{fault_class}-ticket", "kind": "ticket", "query": query,
             "fault_class": fault_class, "expected_ids": ticket_ids[fault_class]},
        ])
    qrels = tmp_path / "qrels.json"
    qrels.write_text(json.dumps(rows), encoding="utf-8")
    result = evaluate_retrieval(KnowledgeBase(), str(qrels), k=3)
    assert result["recall_at_k"] == 1.0
    assert result["mrr_at_10"] == 1.0
    assert result["ndcg_at_10"] == 1.0
    assert result["unsafe_sop_hits"] == 0


def test_knowledge_cli_build_and_evaluate(tmp_path, capsys):
    from telco_marco.cli import main

    index = tmp_path / "knowledge.sqlite"
    main(["index-knowledge", "--output", str(index), "--lexical-only"])
    build_output = json.loads(capsys.readouterr().out)
    assert build_output["documents"] == len(SOP_LIBRARY) + len(TICKET_LIBRARY)

    qrels = tmp_path / "qrels.json"
    qrels.write_text(json.dumps([{
        "query_id": "dns", "kind": "sop",
        "query": "DNS resolver timeout SERVFAIL",
        "expected_ids": ["SOP-CORE-03"],
    }]), encoding="utf-8")
    main([
        "evaluate-retrieval", "--knowledge-index", str(index),
        "--qrels", str(qrels), "--k", "3",
    ])
    evaluation = json.loads(capsys.readouterr().out)
    assert evaluation["recall_at_k"] == 1.0
    assert evaluation["unsafe_sop_hits"] == 0
