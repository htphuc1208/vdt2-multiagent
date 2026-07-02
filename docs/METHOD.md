# TELCO-MARCO Method

## 1. Scope

TELCO-MARCO is a diagnostic copilot for telecom NOC engineers. Its boundary is
deliberate: it reads telemetry, reasons about root cause, requests additional
observations, retrieves approved SOPs, and writes a human handoff brief. It has
no interface for changing network state.

The method should therefore be evaluated as selective diagnostic triage, not
as an autonomous control system.

## 2. EDGAR Loop

`Evidence -> Diagnosis -> Grounded Arbitration -> Acquisition -> Report`

1. **Evidence:** alarm, KPI, log, and topology agents create typed evidence and
   a time-aligned observation profile.
2. **Diagnosis:** an LLM proposes structured root/fault hypotheses constrained
   to real topology nodes and evidence IDs.
3. **Grounded arbitration:** prosecutor, defender, critic, verifier, and judge
   assess support, contradictions, temporal order, propagation, and uncertainty.
4. **Acquisition:** an inconclusive verdict creates bounded read-only telemetry
   requests. New observations re-enter the loop until a conclusion or budget
   exhaustion.
5. **Report:** the system retrieves approved SOPs and emits an operator handoff
   brief with `conclusive_triage` or `inconclusive` status.

## 3. TACG And Evidence

The Topology-Aware Causal Graph contains network elements and observed symptom
nodes. Topology paths constrain whether a candidate can explain downstream
effects. Evidence remains addressable by stable IDs, modality, node, source,
and timestamp.

This provides two guardrails:

- hypotheses cannot cite nonexistent observations or nodes;
- causal support can be audited independently of natural-language rationale.

## 4. LLM-Bounded Verification

The Grounded Verification Layer asks the LLM for structured fields:

- `verified` and `uncertainty`;
- direct root-signal support;
- fault-class support;
- temporal and propagation consistency;
- missing evidence and cited evidence IDs;
- a concise verification basis.

Code validates schema, clamps numeric fields to `[0,1]`, rejects unknown nodes
or evidence IDs, and prevents `verified=true` without cited direct evidence on
the claimed root. Empty or malformed output fails closed. GVL does not read
ground-truth labels or fault-signature lookup tables.

## 5. EWAC-U

EWAC-U is an interpretable monotone scoring family over evidence support,
cross-modal corroboration, causal consistency, historical prior, temporal
precedence, counterfactual propagation, LLM advice/consistency, rebuttals,
verification, and uncertainty.

The raw score is not an optimality theorem and is not treated as a calibrated
probability. Its scientific role is ranking and transparent decomposition.
Safety comes from fixed evidence gates and calibration-selected selective
triage.

Optional EWAC policy calibration uses deterministic constrained empirical-risk
search. Positive evidence terms have non-negative weights; penalty terms remain
non-negative penalties. Verification, uncertainty, margin, agent-chain, and
multi-root gates cannot be learned away.

## 6. Diagnostic Triage Policy

`DiagnosticTriagePolicy` is selected from calibration rows only. Candidate
confidence thresholds are scanned deterministically. For each threshold:

1. apply fixed eligibility gates;
2. count accepted root errors;
3. compute a one-sided Clopper-Pearson error-rate upper bound;
4. retain thresholds whose upper bound is at most `target_risk`;
5. choose maximum coverage, then lower empirical risk, then the higher
   threshold as deterministic tie-breaks.

Default parameters are `target_risk=0.10` and `alpha=0.05`. If no candidate is
feasible, the policy records `feasible=false` and all incidents remain
inconclusive. A malformed or dataset-mismatched policy also fails closed.

Eligibility requires:

- a root candidate;
- a single root or explicit multi-root decomposition;
- uncertainty no greater than the configured bound;
- verified or profile-based diagnostic support.

No network-action modality is part of diagnostic eligibility.

## 7. Active Telemetry Acquisition

When triage is inconclusive, `LLMEvidencePlannerAgent` may propose
`InformationRequest` objects containing a valid node, evidence kinds,
priority, expected information gain, and rationale. Requests are deduplicated
on the blackboard.

An `ActiveTelemetryProvider` is read-only. Fulfilled requests add observations
and trigger another diagnosis iteration. Requests still pending when the query
budget is exhausted become `unavailable`; the final brief turns them into
manual inspection or escalation steps.

## 8. SOP And Ticket RAG

Knowledge retrieval combines:

- SQLite FTS5/BM25 lexical candidates;
- optional remote embeddings and cosine similarity;
- weighted reciprocal-rank fusion;
- metadata compatibility boosts;
- deterministic score normalization and tie-breaking.

Only approved, effective SOPs and resolved tickets are runtime candidates.
Fault class is a ranking hint, not a hard filter. Ticket history contributes a
prior but cannot decide RCA.

Before any embedding request, identifiers are replaced with placeholders. Raw
ticket comments are excluded by allowlist. The audit stores only a query hash,
redacted preview, retrieval mode, latency, candidate IDs/scores, and reranker
outcome. Dense failures degrade to lexical retrieval.

The optional SOP reranker sees only the top retrieved SOP IDs and diagnosis
context. It may reorder existing IDs but cannot add a document. Malformed output
retains deterministic retrieval order.

## 9. Operator Handoff Brief

The handoff brief is the final operational artifact.

For `conclusive_triage`, it contains the selected root/fault, confidence,
evidence references, caveats, and approved SOP recommendations for NOC review.

For `inconclusive`, it contains a ranked shortlist, missing or unavailable
telemetry, and practical human next steps such as inspecting power, collecting
device logs, dispatching a field engineer, or escalating to a domain owner.

The brief LLM cannot change the verdict. Evidence and SOP IDs are validated.
If the brief service fails or returns malformed JSON, a deterministic brief is
still produced.

## 10. Evaluation Protocol

Ground-truth root and fault labels are removed before inference. Public case
identifiers and titles are replaced with opaque values to prevent label leakage.

Primary metrics are:

- root, fault, root+fault, and exact root-set accuracy;
- conclusive-triage coverage, precision, and error rate;
- inconclusive rate;
- active-acquisition request, fulfilled, and unavailable rates;
- mean and percentile latency where available.

Calibration selection uses no test labels. Held-out results load a frozen
policy artifact and report its dataset hash and policy ID.

## 11. Evidence Base And Claims

The synthetic scenario library tests mechanisms under dropped, duplicated,
skewed, and distracting telemetry. RCAEval supplies public metric-only traces.
The Rogers 8 July 2022 outage artifact supplies one sourced public real-incident
retrospective based on CRTC and Rogers disclosures.

These sources do not establish operator-private replay or prospective NOC
deployment. Those remain explicit external-validity gaps.

## 12. Reproduction

```bash
python3 -m pytest -q

python3 -m telco_marco.cli benchmark-export \
  --output /tmp/benchmark.jsonl --trials 60

python3 -m telco_marco.cli evaluate-dataset \
  --dataset /tmp/benchmark.jsonl --split all \
  --output /tmp/results.json

python3 -m telco_marco.cli calibrate-diagnostic-triage \
  --results /tmp/results.json \
  --output /tmp/triage-policy.json
```
