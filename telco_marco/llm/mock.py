"""Deterministic, offline mock LLM backend.

This is a first-class package backend (provider name ``mock``) that emits
grounded, schema-valid structured responses without any network call. It lets
the documented CLI reproduce simulator/benchmark numbers offline and powers the
``provider: mock`` artifacts. The test-suite imports the same class so CI and
documented reproduction share one deterministic code path.

It never invents evidence/SOP/node IDs beyond what the prompt context supplies,
so GVL, EWAC-U, diagnostic triage, and handoff guards still bind exactly as
with a real provider; it only removes the network dependency.
"""
import json


def _json(value):
    return json.dumps(value, ensure_ascii=False)


def _load(value):
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def _refs_for_node(context, node):
    refs = []
    for item in context.get("evidence", []):
        if item.get("node") == node and item.get("id"):
            refs.append(item["id"])
    return refs


def _infer_fault_class_from_text(text, metric_family=""):
    lowered = (text or "").lower()
    rules = [
        ("dns", "dns_resolution_failure"),
        ("fqdn", "dns_resolution_failure"),
        ("name resolution", "dns_resolution_failure"),
        ("fibre", "fibre_cut"),
        ("fiber", "fibre_cut"),
        ("optical", "fibre_cut"),
        ("light loss", "fibre_cut"),
        ("loss of signal", "fibre_cut"),
        ("mains failure", "power_outage"),
        ("battery", "power_outage"),
        ("rectifier", "power_outage"),
        ("siteenergy", "power_outage"),
        ("powerplant", "power_outage"),
        ("config", "config_error"),
        ("parameter", "config_error"),
        ("prb", "prb_congestion"),
        ("congestion", "prb_congestion"),
        ("resource pressure", "prb_congestion"),
        ("scheduler", "prb_congestion"),
        ("overload", "core_nf_overload"),
        ("cpu load", "core_nf_overload"),
        ("worker pool saturated", "core_nf_overload"),
        ("queue", "core_nf_overload"),
        ("admission control", "core_nf_overload"),
        ("registration", "core_nf_overload"),
        ("sctp", "s1_ng_signalling_failure"),
        ("ng setup", "s1_ng_signalling_failure"),
        ("signalling", "s1_ng_signalling_failure"),
        ("cell", "cell_outage"),
        ("out_of_service", "cell_outage"),
        ("link", "transport_link_failure"),
        ("transport", "transport_link_failure"),
        ("unreachable", "transport_link_failure"),
    ]
    for token, fault_class in rules:
        if token in lowered:
            return fault_class
    metric_family = (metric_family or "").strip()
    metric_map = {
        "queue": "core_nf_overload",
        "cpu": "core_nf_overload",
        "power": "power_outage",
        "signalling": "s1_ng_signalling_failure",
        "dns": "dns_resolution_failure",
        "prb": "prb_congestion",
        "optical": "fibre_cut",
        "loss": "transport_link_failure",
        "errors": "transport_link_failure",
        "availability": "cell_outage",
    }
    if metric_family in metric_map:
        return metric_map[metric_family]
    if metric_family:
        return metric_family
    return "unknown_fault"


class StructuredFakeLLM:
    """Deterministic provider that emits grounded structured responses.

    Used both by the test-suite and by the runtime ``mock`` backend.
    """

    name = "mock"
    model = "deterministic"

    def __init__(self):
        self.calls = []

    def complete(self, system, user, **kwargs):
        self.calls.append((system, user, kwargs))
        context = _load(user)

        if "connectivity check" in system:
            return "OK"
        if "LLM OBSERVATION FUSION INTERPRETER" in system:
            return self._observation(context)
        if "PRIMARY telecom NOC root-cause analyst" in system:
            return self._hypotheses(context)
        if "LLM BOUNDED VERIFIER" in system:
            return self._verification(context)
        if "ADVERSARIAL CRITIC" in system:
            return self._critiques(context)
        if "ACTIVE EVIDENCE PLANNER" in system:
            return self._requests(context)
        if "LLM ARBITRATION ADVISOR" in system:
            return self._rankings(context)
        if "LLM COUNTERFACTUAL STRESS TESTER" in system:
            return self._counterfactual(context)
        if "incident commander preparing a handoff brief" in system:
            return self._brief(context)
        if "senior telecom NOC engineer" in system:
            return self._direct_rca(context)
        if "PROSECUTOR agent" in system:
            return (
                f"The cited evidence and temporal order support "
                f"{context.get('root_node', 'the proposed root')}."
            )
        if "DEFENDER/SKEPTIC" in system:
            return (
                f"No stronger grounded objection to "
                f"{context.get('root_node', 'the proposed root')} is present."
            )
        if "You are the JUDGE" in system:
            return (
                f"The verdict for {context.get('root_node', 'the proposed root')} "
                "follows the verified evidence, uncertainty, and margin."
            )
        if "Summarize the given structured incident facts" in system:
            return "Grounded incident summary."
        return _json({"status": "ok"})

    @staticmethod
    def _observation(context):
        candidates = []
        for index, item in enumerate(context.get("profile", [])):
            refs = item.get("evidence_refs", [])[:4]
            if not refs:
                continue
            candidates.append({
                "node_ref": item["node_ref"],
                "role_hint": "candidate" if index == 0 else "symptom",
                "confidence": max(0.55, 0.92 - index * 0.08),
                "rationale": "Grounded in the fused observation profile.",
                "evidence_refs": refs,
                "risk_notes": [],
            })
        return _json({
            "narrative": "Grounded interpretation of fused observations.",
            "candidates": candidates,
        })

    @staticmethod
    def _hypotheses(context):
        proposals = []
        candidates = context.get("diagnostic_tool_audit", [])
        evidence = context.get("evidence", [])
        profiles = {
            item.get("node"): item
            for item in context.get("time_aligned_observation_profile", [])
        }
        cross_modal_refs = []
        for modality in ("log", "kpi"):
            for profile in context.get("time_aligned_observation_profile", []):
                if profile.get("modalities", {}).get(modality):
                    for ref in profile.get("evidence_refs", []):
                        if ref not in cross_modal_refs:
                            cross_modal_refs.append(ref)
                            break
                    break
        candidate_refs = []
        for candidate in candidates:
            for ref in candidate.get("evidence_refs", []):
                if ref not in candidate_refs:
                    candidate_refs.append(ref)
        for item in candidates[:3]:
            node = item.get("node_ref")
            refs = list(dict.fromkeys(
                profiles.get(node, {}).get("evidence_refs", [])
                + cross_modal_refs
                + item.get("evidence_refs", [])
                + candidate_refs
            ))
            refs.extend(ref for ref in _refs_for_node(context, node) if ref not in refs)
            if len(refs) < 2:
                refs.extend(
                    row["id"] for row in evidence
                    if row.get("id") and row["id"] not in refs
                )
            if not node or len(refs) < 2:
                continue
            profile = profiles.get(node, {})
            root_text = " ".join(
                str(row.get("summary", ""))
                for row in evidence
                if row.get("node") == node
            )
            evidence_text = " ".join(
                str(row.get("summary", ""))
                for row in evidence
                if row.get("id") in refs
            )
            fault_class = _infer_fault_class_from_text(
                root_text or (evidence_text + " " + str(item.get("rationale", ""))),
                profile.get("metric_family") or "",
            )
            proposals.append({
                "root_node": node,
                "fault_class": fault_class,
                "evidence_refs": refs[:20],
                "confidence": max(0.55, float(item.get("root_score", 0.8))),
                "reasoning": item.get("rationale") or "Grounded diagnostic tool candidate.",
                "falsification_test": f"Check direct root signals on {node}.",
            })
        return _json({"hypotheses": proposals})

    @staticmethod
    def _verification(context):
        hyp = context.get("hypothesis", {})
        root = hyp.get("root_node", "")
        evidence = context.get("evidence", [])
        cited = set(hyp.get("evidence_refs", []))
        root_evidence = [
            item for item in evidence
            if item.get("node") == root
            and item.get("kind") in {"alarm", "log", "kpi"}
            and (not cited or item.get("id") in cited)
        ]
        if not root_evidence:
            root_evidence = [
                item for item in evidence
                if item.get("node") == root
                and item.get("kind") in {"alarm", "log", "kpi"}
            ]
        direct_refs = [item["id"] for item in root_evidence if item.get("id")]
        alarm_log_refs = [
            item["id"] for item in root_evidence
            if item.get("id") and item.get("kind") in {"alarm", "log"}
        ]
        root_signal = bool(direct_refs)
        root_times = [
            item.get("t") for item in root_evidence
            if isinstance(item.get("t"), (int, float))
        ]
        root_t = min(root_times) if root_times else None
        parents = {}
        for edge in context.get("topology_edges", []):
            parent = edge.get("parent")
            child = edge.get("child")
            if parent and child:
                parents.setdefault(child, set()).add(parent)
        ancestors = set()
        frontier = list(parents.get(root, set()))
        while frontier:
            node = frontier.pop()
            if node in ancestors:
                continue
            ancestors.add(node)
            frontier.extend(parents.get(node, set()))

        def _root_worthy(item):
            if item.get("kind") == "alarm":
                return item.get("severity") in {"critical", "major"}
            if item.get("kind") == "log":
                return item.get("severity") == "ERROR"
            if item.get("kind") == "kpi":
                return (
                    float(item.get("anomaly_score", 0.0)) >= 3.0
                    and float(item.get("persistence", 0.0)) >= 0.1
                )
            return False

        earlier_upstream = [
            item for item in evidence
            if item.get("node") in ancestors
            and isinstance(item.get("t"), (int, float))
            and root_t is not None
            and item["t"] < root_t
            and _root_worthy(item)
        ]
        downstream = set(context.get("downstream_nodes", []))
        downstream_evidence = [
            item for item in evidence
            if item.get("node") in downstream
            and item.get("kind") in {"alarm", "log", "kpi"}
        ]
        downstream_times = [
            item.get("t") for item in downstream_evidence
            if isinstance(item.get("t"), (int, float))
        ]
        temporal = (
            1.0 if root_t is not None
            and (not downstream_times or root_t <= min(downstream_times))
            and not earlier_upstream
            else 0.0
        )
        if not downstream:
            propagation = 1.0
        elif downstream_evidence:
            impacted = {item.get("node") for item in downstream_evidence}
            propagation = min(1.0, len(impacted) / max(1, len(downstream)))
        else:
            propagation = 0.0
        modalities = {item.get("kind") for item in root_evidence}
        verified = bool(root_signal and temporal >= 1.0)
        uncertainty = (
            0.18 if verified and len(modalities) >= 2
            else 0.3 if verified
            else 0.9
        )
        missing = []
        if not root_signal:
            missing.append(f"direct root telemetry on {root}")
        if temporal < 1.0:
            if earlier_upstream:
                missing.append("earlier upstream evidence contradicts the claimed root")
            else:
                missing.append("root-before-effect temporal ordering")
        if propagation == 0.0 and downstream:
            missing.append("topology-consistent downstream impact")
        return _json({
            "verified": verified,
            "uncertainty": uncertainty,
            "root_signal_present": root_signal,
            "fault_class_supported": hyp.get("fault_class") != "unknown_fault",
            "propagation_consistency": propagation,
            "temporal_consistency": temporal,
            "missing_evidence": missing,
            "evidence_refs": direct_refs + [
                item["id"] for item in downstream_evidence[:6]
                if item.get("id") and item["id"] not in direct_refs
            ],
            "verification_basis": (
                "Rejected because earlier upstream telemetry is more causally prior."
                if earlier_upstream
                else "Grounded in cited root telemetry and topology timing."
            ),
            "automation_eligible": bool(alarm_log_refs),
        })

    @staticmethod
    def _critiques(context):
        critiques = []
        for item in context.get("hypotheses", []):
            refs = [
                ev["id"] for ev in item.get("evidence", [])
                if ev.get("id")
            ][:4]
            critiques.append({
                "hypothesis_id": item["id"],
                "support": "The cited evidence supports the candidate.",
                "objections": [],
                "missing_evidence": [],
                "evidence_refs": refs,
                "confidence_adjustment": 0.0,
            })
        return _json({"critiques": critiques})

    @staticmethod
    def _requests(context):
        hypotheses = context.get("hypotheses", [])
        selected = hypotheses[0] if hypotheses else {}
        nodes = context.get("valid_nodes", [])
        upstream = selected.get("upstream_nodes", [])
        symptoms = context.get("symptom_nodes", [])
        node = (
            upstream[0] if upstream
            else selected.get("root_node") or (nodes[0] if nodes else "")
        )
        if not selected and symptoms:
            # Without a grounded hypothesis, the mock may ask for more data on
            # an observed symptom, but it must not infer a hidden root from the
            # fault-class label.
            node = symptoms[0]
        return _json({"requests": [{
            "node_ref": node,
            "evidence_kinds": ["alarm", "log", "kpi"],
            "rationale": "Collect direct root evidence to reduce uncertainty.",
            "expected_information_gain": 0.9,
            "priority": 1,
            "hypothesis_id": selected.get("id"),
        }] if node else []})

    @staticmethod
    def _rankings(context):
        rankings = []
        for index, item in enumerate(context.get("hypotheses", []), 1):
            refs = [
                ev["id"] for ev in item.get("evidence", [])
                if ev.get("id")
            ][:6]
            rankings.append({
                "hypothesis_id": item["id"],
                "rank": index,
                "confidence": max(0.5, 0.95 - index * 0.08),
                "rationale": "Ranked by verified grounded evidence.",
                "evidence_refs": refs,
                "risk_notes": [],
            })
        return _json({"rankings": rankings})

    @staticmethod
    def _counterfactual(context):
        checks = []
        for item in context.get("hypotheses", [])[:3]:
            checks.append({
                "hypothesis_id": item["id"],
                "status": "passed",
                "claim": "No supplied evidence contradicts this candidate.",
                "rationale": "The counterfactual check is grounded in cited evidence.",
                "evidence_refs": item.get("evidence_refs", [])[:6],
                "uncertainty_delta": 0.0,
                "information_requests": [],
            })
        return _json({
            "summary": "Grounded counterfactual checks passed.",
            "overall_risk": 0.0,
            "checks": checks,
        })

    @staticmethod
    def _brief(context):
        verdict = context.get("verdict") or {}
        hypotheses = context.get("top_hypotheses", [])
        chosen = hypotheses[0] if hypotheses else {}
        recommendations = context.get("sop_recommendations", [])
        return _json({
            "status": context.get("triage_status", "inconclusive"),
            "diagnosis": (
                f"{chosen.get('fault_class', 'unknown_fault')} at "
                f"{chosen.get('root_node', 'unknown')}"
            ),
            "confidence": verdict.get("confidence", 0.0),
            "evidence_refs": chosen.get("evidence_refs", [])[:6],
            "missing_data": chosen.get("missing_evidence", []),
            "recommended_next_steps": (
                ["NOC review the recommended SOP and cited evidence."]
                if recommendations else
                ["Collect missing telemetry and escalate to the domain owner."]
            ),
            "recommended_sop_ids": [
                item["sop_id"] for item in recommendations[:3]
            ],
        })

    @staticmethod
    def _direct_rca(context):
        evidence = context.get("evidence", [])
        alarms = [
            item for item in evidence
            if item.get("kind") == "alarm"
            and item.get("severity") in {"critical", "major"}
        ]
        alarms.sort(key=lambda item: item.get("t", 10**9))
        selected = alarms[0] if alarms else (evidence[0] if evidence else {})
        node = selected.get("node", "ABSTAIN")
        refs = [item["id"] for item in evidence if item.get("node") == node][:3]
        if len(refs) < 2:
            refs.extend(
                item["id"] for item in evidence
                if item.get("id") and item["id"] not in refs
            )
        fault = _infer_fault_class_from_text(
            " ".join(
                str(item.get("summary", "")) + " " + str(item.get("type", ""))
                for item in evidence
                if item.get("node") == node
            )
        )
        return _json({
            "root_node": node,
            "fault_class": fault,
            "confidence": 0.9,
            "evidence_refs": refs[:3],
            "reason": "Selected from grounded telemetry.",
        })


# Public alias: the runtime backend name is ``mock``.
MockLLM = StructuredFakeLLM
