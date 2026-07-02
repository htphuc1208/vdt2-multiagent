# TELCO-MARCO

TELCO-MARCO is a research prototype for a telecom diagnostic copilot. It
collects telemetry, proposes and verifies root-cause hypotheses, retrieves
approved SOPs, and produces an operator handoff brief. The runtime has no
network-change interface: the NOC engineer is the final decision maker.

The EDGAR loop is:

`Evidence -> Diagnosis -> Grounded Arbitration -> Acquisition -> Report`

## Core Method

1. **TACG:** a topology-aware causal graph joins network elements, alarms,
   KPIs, logs, timing, and dependency paths.
2. **LLM-first diagnosis:** the LLM proposes structured hypotheses from the
   evidence context. Code validates node IDs, evidence IDs, and schema.
3. **LLM-bounded GVL:** the verifier assesses direct root support, temporal and
   propagation consistency, uncertainty, and missing evidence. Unsupported or
   malformed output fails closed.
4. **EWAC-U:** an interpretable monotone evidence score combines support,
   causal consistency, rebuttals, and uncertainty. It is not claimed to be an
   optimal or intrinsically calibrated probability.
5. **Active telemetry acquisition:** inconclusive diagnosis produces bounded
   `InformationRequest` objects. A read-only telemetry provider may fulfill
   them before the next diagnosis iteration.
6. **Hybrid SOP/ticket RAG:** SQLite FTS5/BM25, optional remote embeddings,
   reciprocal-rank fusion, metadata compatibility, redaction, and deterministic
   fallback retrieve current approved SOPs and resolved ticket history.
7. **Human handoff:** each run ends with either `conclusive_triage` or
   `inconclusive`, including evidence, missing telemetry, and practical NOC
   next steps. SOPs are recommendations for human review.

## Triage Calibration

Conclusive triage is a selective-classification operating point, not a claim
that every incident can be diagnosed safely. `DiagnosticTriagePolicy` is fit on
the calibration split only. It selects the highest-coverage confidence
threshold whose one-sided Clopper-Pearson accepted-error upper bound is below
`target_risk`.

Hard gates remain fixed:

- a real root candidate exists;
- multi-root incidents are explicitly decomposed;
- uncertainty is within the configured bound;
- the candidate has verified or profile-based diagnostic support.

An invalid, infeasible, or dataset-mismatched policy produces `inconclusive`.
It never relaxes the diagnosis gates.

## Outputs And Metrics

The final `Operator Handoff Brief` contains:

- triage status and diagnosis;
- raw/calibrated confidence and policy threshold when available;
- valid evidence references;
- approved SOP recommendations for conclusive cases;
- unavailable telemetry and concrete manual NOC checks for inconclusive cases.

Dataset evaluation reports root accuracy, fault-class accuracy, joint
root+fault accuracy, exact root-set accuracy, conclusive-triage coverage,
precision/error rate, inconclusive rate, active-acquisition rates, and latency.

## Quickstart

Python 3.9+ is required. Configure an OpenAI-compatible completion backend:

```bash
export TELCO_MARCO_LLM=openai
export OPENAI_API_KEY=...
export TELCO_MARCO_MODEL=gpt-4o-mini

python3 -m telco_marco.cli list
python3 -m telco_marco.cli run --scenario 0
python3 -m telco_marco.cli run --scenario 8 --html /tmp/handoff.html
```

The test suite uses `StructuredFakeLLM` and runs offline:

```bash
python3 -m pytest -q
```

## Calibrate Diagnostic Triage

Export or import a benchmark with `calibration` and `test` rows, evaluate both
splits, then freeze and apply the policy:

```bash
python3 -m telco_marco.cli evaluate-dataset \
  --dataset /tmp/benchmark.jsonl --split all \
  --output /tmp/results-all.json

python3 -m telco_marco.cli calibrate-diagnostic-triage \
  --results /tmp/results-all.json \
  --output /tmp/diagnostic-triage-policy.json \
  --target-risk 0.10 --alpha 0.05

python3 -m telco_marco.cli evaluate-dataset \
  --dataset /tmp/benchmark.jsonl --split test \
  --diagnostic-triage-policy /tmp/diagnostic-triage-policy.json \
  --output /tmp/results-test.json

python3 -m telco_marco.cli risk-coverage \
  --results /tmp/results-test.json \
  --eligibility-key diagnostic_triage_eligible
```

The policy artifact stores its source dataset hash. Applying it to another
dataset fails closed so a held-out result cannot silently use an unrelated
operating point.

## Knowledge RAG

Dense indexing uses a completion-independent embedding configuration. All text
is redacted before an embedding request, and raw ticket comments are excluded.

```bash
export TELCO_MARCO_EMBEDDING_PROVIDER=openai-compatible
export TELCO_MARCO_EMBEDDING_MODEL=text-embedding-3-small
export TELCO_MARCO_EMBEDDING_API_KEY=...

python3 -m telco_marco.cli index-knowledge \
  --output /tmp/knowledge.sqlite \
  --embedding-provider openai-compatible \
  --embedding-model text-embedding-3-small

python3 -m telco_marco.cli run --scenario 8 \
  --knowledge-index /tmp/knowledge.sqlite
```

If the dense index, credentials, or query API is unavailable, retrieval
degrades to audited lexical BM25 and does not stop diagnosis.

## Evidence And Case Study

- The public RCAEval adapter evaluates label-isolated metric traces.
- `artifacts/telco-case-study.rogers-2022.json` is a retrospective public
  real-incident case based on official CRTC and Rogers sources.
- The Rogers artifact does not claim operator-private telemetry replay or live
  deployment.
- `artifacts/telco-case-study.pending.json` tracks the remaining private replay
  gap.

## Repository

```text
telco_marco/
  agents/       perception, diagnosis, verification, consensus, handoff
  core/         schemas, TACG, blackboard, orchestrator, reports
  data/         topology, scenarios, adapters, knowledge RAG, RCAEval
  llm/          completion, embedding, and offline fake backends
  benchmark.py  label-isolated dataset evaluation
  diagnostic_triage.py  CP-calibrated selective triage policy
tests/          unit and integration tests
docs/           method, benchmark protocol, report, and paper
```

## Limitations

Results depend on topology and telemetry quality. Public metric-only traces do
not reproduce private alarm/log/ticket context. The synthetic library is for
mechanism testing, while the Rogers case is retrospective public evidence.
Production readiness still requires operator-private replay, domain-specific
calibration, security review of read-only telemetry connectors, and prospective
NOC evaluation.
