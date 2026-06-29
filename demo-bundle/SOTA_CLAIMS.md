# TELCO-MARCO SOTA-facing claim ledger

This file is generated from runtime artifacts, not hand-written claims.

## Aggregate readiness

- Mean readiness: `1.000`
- Root accuracy: `100.0%`
- Fault-class accuracy: `100.0%`
- Unsafe acceptance: `0.0%`
- LLM active/fallback avg: `1.0` / `9.0`

## Claims, evidence, caveats

| # | Claim | Evidence | Caveat | Reproduce |
|---:|---|---|---|---|
| 1 | TAMO-facing multimodal perception is implemented as a runtime artifact, not only prose. | TAMO present_rate=1.000<br>observation_profile coverage=1.000<br>diagnostic_tool_audit coverage=1.000<br>llm_observation_interpretation coverage=0.000<br>llm_self_consistency coverage=0.000 | Mock/offline runs use deterministic fusion; real LLM interpretation/self-consistency coverage requires a configured provider and --llm-samples > 1. | `python3 -m telco_marco.cli evaluate-sota-readiness --trials 9 --output /tmp/sota-readiness.json` |
| 2 | mABC-facing multi-agent consensus is represented by auditable weighted specialist votes plus a one-vote robustness stress test. | mABC present_rate=1.000<br>agent_chain_audit coverage=1.000<br>consensus_robustness_audit coverage=1.000<br>llm_counterfactual_audit coverage=0.000 | Votes are evidence/EWAC/GVL derived. The robustness check is a simple single-vote perturbation audit, not blockchain finality; LLM counterfactual coverage requires a real backend. | `python3 -m telco_marco.cli run --scenario 8 --html /tmp/report.html` |
| 3 | MAS-SLM-facing NOC workflow is end-to-end: diagnosis, planner, HITL, sandbox executor, validation and SLM export. | MAS-SLM present_rate=1.000<br>procedure_flow coverage=1.000<br>execution_trace coverage=1.000<br>llm_usage_audit coverage=1.000 | The executor is sandboxed; production comparison needs live OSS/NMS adapters or operator replay traces. | `python3 -m telco_marco.cli export-planner-distill --output /tmp/planner_sft_rft.jsonl` |
| 4 | Flow-of-Action-facing SOP constraints are enforced before any remediation validation claim. | Flow-of-Action present_rate=1.000<br>procedure_flow coverage=1.000<br>execution_trace coverage=1.000<br>unsafe_acceptance_rate=0.000 | SOP-DRAFT procedures are intentionally non-executable until engineer approval or validated SOPs exist. | `python3 -m telco_marco.cli run --scenario 5 --require-approval` |
| 5 | The SOTA-facing claim is honest and bounded by runtime evidence plus explicit caveats. | mean_readiness_score=1.000<br>root_accuracy=1.000<br>fault_class_accuracy=1.000<br>avg_llm_active_count=1.000<br>avg_llm_fallback_count=9.000 | Architectural readiness must be combined with public RCAEval/operator-data results before claiming broad SOTA. | `python3 -m telco_marco.cli evaluate-calibrated-arbiter --dataset /tmp/re1.jsonl --predictions /tmp/baro.jsonl` |

## SOTA-family proxy ablation

| Method | Family gap | Root | Fault | Accept | Unsafe | E2E workflow |
|---|---|---:|---:|---:|---:|---:|
| full_telco_marco | none: multimodal + weighted consensus + workflow + SOP gates | 66.7% | 66.7% | 66.7% | 0.0% | 66.7% |
| no_TAMO_proxy_single_agent_rag | no tool-assisted multimodal/topology fusion | 0.0% | 0.0% | 83.3% | 83.3% | 0.0% |
| no_mABC_proxy_flat_vote | no evidence-weighted specialist consensus | 16.7% | 33.3% | 83.3% | 66.7% | 0.0% |
| no_MAS_SLM_proxy_signature_only | root/fault prediction without planner/executor/HITL workflow | 66.7% | 66.7% | 66.7% | 0.0% | 0.0% |
| no_FoA_proxy_relaxed_safety_gates | diagnosis allowed without verification/uncertainty gates | 50.0% | 66.7% | 66.7% | 16.7% | 50.0% |

## Interpretation

Rows are proxy ablations, not official reproductions of the named SOTA papers. A competitive TELCO-MARCO claim should improve or preserve safety/e2e workflow success when these mechanism families are present together.
