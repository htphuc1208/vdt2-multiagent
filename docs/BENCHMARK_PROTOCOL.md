# TELCO-MARCO Benchmark Protocol

This protocol now measures TELCO-MARCO only. Built-in heuristic, oracle, direct
LLM, CoT and ReAct baselines have been removed from this project. Future
published-method comparisons should use a new explicit integration contract
rather than the removed in-repo baseline registry.

## Dataset Contract

`benchmark-export` and `import-rcaeval` write label-bearing JSONL fixtures for
evaluation. Before inference, `evaluate-dataset` strips `ground_truth_root`,
`ground_truth_fault_class`, `ground_truth_roots` and concurrent-fault labels from
the incident view passed to EDGAR.

```bash
python3 -m telco_marco.cli benchmark-export \
  --output artifacts/synthetic-v1.jsonl --trials 60

python3 -m telco_marco.cli evaluate-dataset \
  --dataset artifacts/synthetic-v1.jsonl \
  --split test \
  --bootstrap-samples 2000 \
  --output artifacts/synthetic-v1-results.json
```

## Public RCAEval Import

RCAEval import now writes only the canonical TELCO-MARCO benchmark JSONL. It no
longer exports BARO or proxy prediction files.

```bash
python3 -m telco_marco.cli import-rcaeval \
  --source data/rcaeval \
  --systems RE1-OB,RE1-SS,RE1-TT,RE2-OB,RE2-SS,RE2-TT,RE3-OB,RE3-SS,RE3-TT \
  --output artifacts/rcaeval-all.jsonl

python3 -m telco_marco.cli evaluate-dataset \
  --dataset artifacts/rcaeval-all.jsonl \
  --split test \
  --bootstrap-samples 1000 \
  --seed 7 \
  --output artifacts/rcaeval-results.json
```

## Reported Metrics

The artifact reports TELCO-MARCO diagnostic root accuracy, fault-class accuracy,
root+fault accuracy, exact root-set accuracy, conclusive-triage coverage,
conclusive precision/error, inconclusive rate, active-acquisition rates,
latency, and confidence intervals.

`paired_comparisons_vs_telco_marco` is intentionally empty until a new external
comparison protocol is added.

## LLM Provider Matrix

`evaluate-llm-matrix` remains available for comparing configured TELCO-MARCO
runtime providers on the same bounded case list. It measures the full method's
root/fault/root+fault accuracy, conclusive-triage coverage/error, latency,
token/cost estimates, GVL rejection and guardrail rejection.

```bash
python3 -m telco_marco.cli evaluate-llm-matrix \
  --dataset artifacts/rcaeval-all.jsonl \
  --split test \
  --providers openai:gpt-4o-mini,deepseek:deepseek-v4-pro \
  --case-limit 30 \
  --pricing-file artifacts/llm-pricing.json \
  --output artifacts/llm-matrix.json
```

## Synthetic Generator Scope

The simulator uses latent Telco NOC templates with varied alarm names, noisy
vendor-style logs, KPI drift, clock skew, dropped/duplicate telemetry,
distractors and optional concurrent faults. Those templates generate incidents;
they are not exported as a runtime lookup table for diagnosis or verification.
