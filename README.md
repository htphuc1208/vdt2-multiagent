# 🛰️ TELCO-MARCO

**Telecom Multi-Agent Reasoning & Consensus Orchestration** — a runnable research
prototype of a multi-agent system for telecommunication network **incident
troubleshooting** and **root-cause analysis (RCA)**.

> Research method: *Topology-aware causal reasoning + evidence-weighted adversarial
> consensus + grounded verification*, driven by an **EDGAR** loop
> (**E**vidence → **D**iagnosis → **G**rounded **A**rbitration → **R**emediation).

The prototype runs **fully offline with no API key** (deterministic mock LLM
backend), and can optionally run in **LLM-first mode** with a real
OpenAI-compatible LLM. In LLM-first mode, the model proposes diagnosis and SOP
plans; deterministic components become guardrails, verifiers, and fallbacks.

---

## Why this design

Specialized agents collaborate over a shared **Topology-Aware Causal Graph (TACG)**.
Each candidate root cause is a *falsifiable, evidence-grounded hypothesis*.
Disagreements are resolved by an **Evidence-Weighted Adversarial Consensus (EWAC)**
("Prosecutor / Defender / Judge") rather than naïve voting, and every hypothesis
must pass a **Grounded Verification Layer (GVL)** before acceptance — directly
attacking LLM hallucination.

### Five novel pillars
1. **TACG** — fuses topology + alarms + KPIs + logs; constrains the hypothesis
   search space and enforces causal plausibility (coverage + parsimony/specificity).
2. **EWAC-U** — uncertainty-aware confidence
   `C(H) = [w₁E + w₂S + w₃G + w₄P + w₅T + w₆K − w₇R − w₈(1−V) − w₉U] / Z`
   (Evidence strength, cross-modality corroboration, causal consistency G,
   historical Prior, Temporal precedence, counterfactual propagation K,
   Rebuttal penalty, Verification gate V, explicit Uncertainty U).
   Acceptance requires `verified ∧ U≤Umax ∧ margin≥δ ∧ conf≥τ`.
3. **TimeAlignedObservationProfile + DiagnosticToolAudit + GVL** —
   tool-assisted multimodal fusion plus auditable root-localization,
   fault-classification, SOP-matching and propagation tools; followed by
   fault-signature-aware verification, evidence-or-abstain, causal propagation
   checks, and ranked telemetry requests when observations are missing.
4. **SOP-constrained Procedure Flow + Agent-Chain Audit** — accepted RCA must
   compile into an executable SOP flow with grounded preconditions, rollback,
   HITL state and validation; EWAC also emits a weighted specialist-agent
   consensus certificate (`AgentChainAudit`) rather than relying on an opaque
   score.
5. **Calibration-only Shortlist Reranker + Reliability-Calibrated Expert
   Arbiter** — reselects among TELCO-MARCO's top-k metric candidates using
   calibration buckets (`source_root_fault`, `source_root`, `source_rank`), then
   learns which diagnostic expert/tool is reliable for a source/domain,
   predicted root, and confidence bucket from calibration/history. A
   calibration-only fault-class corrector then fixes systematic metric-label
   confusions (for example cpu/mem/disk patterns) without changing the selected
   root or enabling automation.

### Key design decisions (improved prototype)
- **No data leakage:** the Validation agent checks post-remediation observable
  state (alarm clearance, KPI recovery) without reading ground-truth labels.
- **Per-step HITL approval:** each remediation step carries an approval state
  (`auto`/`pending`/`approved`/`rejected`); high-risk steps are gated until a
  human approves. Use `--require-approval` on CLI to enable.
- **Procedure-flow + sandbox execution gate:** an accepted verdict must satisfy
  selected SOP preconditions, rollback coverage, HITL approval and a sandboxed
  `ExecutionTrace` before validation can report recovery.
- **Agent-chain consensus audit:** each final decision includes deterministic
  weighted votes from telemetry, dependency, fault-mapping, verifier, defender,
  historian and judge roles, making the consensus comparable to mABC-style
  governance without losing EWAC grounding. A small `ConsensusRobustnessAudit`
  then checks whether the consensus survives dropping/flipping one specialist
  vote, which is easy to explain during defense.
- **8 realistic noise models:** including `dropped_alarm` (telemetry loss),
  `duplicate_storm` (flapping), and `clock_skew` (NTP desync).
- **Extended evaluation metrics:** precision, recall, abstention rate, and
  per-incident latency alongside the original accuracy + calibration.
- **Harder scenarios:** `build_hard_scenario(variant="missing_root")` removes
  the root FM alarm while preserving other modalities; a matching root ERROR log
  can still verify the cause. `variant="missing_root_evidence"` removes both
  root alarm and root ERROR log, forcing abstention + active telemetry requests.
- **Degraded-telemetry reasoning:** if the root alarm is lost, a matching root
  ERROR-log signature can still verify the cause. If both direct signals are
  missing, the system abstains and requests high-information alarm/log/KPI
  observations. An optional `ActiveTelemetryProvider` can fulfill requests and
  trigger re-diagnosis.
- **LLM-first agents with hard guardrails:** with a real backend,
  `LLMObservationFusionAgent` interprets fused alarm/KPI/log/topology profiles,
  `DiagnosticToolAudit` exposes root/fault/SOP/propagation tool outputs to the
  LLM context,
  `LLMHypothesisAgent` is the primary diagnostician via structured JSON,
  optional `LLMSelfConsistencyVote` aggregates multiple validated diagnosis
  samples (`--llm-samples`) as a bounded EWAC `LC` component,
  `LLMStructuredCriticAgent` adds falsification-oriented arbitration critique,
  `LLMArbitrationAdvisorAgent` provides validated ranking advice before EWAC,
  `LLMCounterfactualAuditAgent` stress-tests accepted verdicts and can only
  increase uncertainty/add rebuttals/request telemetry before remediation,
  `LLMEvidencePlannerAgent` chooses high-information telemetry requests when
  the verdict is inconclusive,
  `LLMRemediationPlannerAgent` selects/composes SOP-grounded action plans, the
  `LLMProvisionalSOPDraftAgent` drafts non-executable SOP-gap handoff procedures,
  `LLMRiskReviewerAgent` performs tightening-only safety review,
  an LLM tool router maps approved SOP steps to whitelisted sandbox tools,
  debate moderator renders grounded Prosecutor/Defender/Judge turns, and
  `LLMIncidentBriefAgent` writes a NOC handoff brief. Each output is grounded in
  blackboard evidence/SOP IDs and cannot bypass GVL, EWAC-U, ProcedureFlow, HITL
  or validation. No-op/fallback deterministic with MockLLM.
- **Production data seam:** `TelemetryAdapter`/`DictAdapter` ingest FM/PM/CMDB
  JSON through the same EDGAR orchestrator.
- **Public benchmark bridge:** `import-rcaeval` maps public RCAEval RE1/RE2/RE3
  Online Boutique, Sock Shop, and Train Ticket datasets into the same
  label-isolated JSONL protocol and exports BARO-style case-aligned baseline
  prediction files.
- **Runtime SOTA alignment card:** each EDGAR run emits a scorecard that maps
  produced blackboard artifacts to TAMO, mABC, MAS-SLM and Flow-of-Action
  directions, so SOTA-facing claims are backed by runtime evidence.
  `evaluate-sota-readiness` aggregates those cards and exports a
  `sota_defense_card` claim ledger with evidence/caveats/reproduce commands.
- **Runtime LLM usage audit:** every run also summarizes which LLM-first agents
  were active versus deterministic fallback, plus token/cost metering, GVL and
  guardrail rejection counters, and the guardrail attached to
  each call site.

### Incident-handling alignment

TELCO-MARCO is positioned as a NOC/telco-operation copilot, not just a root-label
classifier:

| NOC workflow need | TELCO-MARCO mechanism | Operator-facing output |
|---|---|---|
| Ingest heterogeneous telemetry | Alarm/KPI/Log/Topology agents + typed Evidence | Evidence IDs with source, node, timestamp, modality |
| Localize the causal root | TACG + Causal Analyst + Hypothesis Generator | Ranked root-cause hypotheses with causal paths |
| Avoid unsafe automation | Prosecutor/Defender/Verifier + EWAC-U gates | Verdict: accept/abstain, confidence, uncertainty, rationale |
| Handle missing telemetry | LLMEvidencePlanner + Evidence Acquisition fallback | Ranked `InformationRequest`s for FM/PM/log/topology data |
| Support remediation | LLM/SOP Planner + LLM risk review + ProcedureFlow + Risk/HITL + sandbox ExecutionTrace + Validation | SOP flow, rollback, approval state, tool trace, recovery check |

### Positioning against recent SOTA directions

| SOTA direction | What it emphasizes | TELCO-MARCO competitive response |
|---|---|---|
| TAMO | Tool-assisted multimodal perception + root/fault tools | `TimeAlignedObservationProfile` + `DiagnosticToolAudit` root/fault/SOP/propagation tools + `LLMObservationFusionAgent`, TACG/Profile-EWAC, root+fault metric and public RCAEval bridge |
| mABC | multi-agent workflow + weighted/decentralized voting | EWAC-U plus `AgentChainAudit` with specialist weighted votes, evidence refs, and `ConsensusRobustnessAudit` single-vote stress test |
| MAS-SLM | telecom troubleshooting workflow, planner, executor, HITL, SLM planner tuning | EDGAR NOC flow, LLM-first SOP planner + tightening-only LLM risk review, LLM-routed sandbox executor/`ExecutionTrace`, ProcedureFlow gate, HITL/operator brief, `export-planner-distill` SFT/RFT JSONL |
| Flow-of-Action | SOP-constrained RCA to reduce ReAct drift; SOP generation for gaps | SOP precondition grounding, executable ProcedureFlow, rollback/validation gates, LLM-drafted but non-executable `SOP-DRAFT-*` fallback for long-tail faults |

---

## Architecture

```
Orchestration:  Coordinator / EDGAR state machine
Perception:     Alarm · KPI · Log · Topology agents       -> typed Evidence
Reasoning:      DiagnosticToolAgent · LLMHypothesisAgent primary
                Causal/Hypothesis fallback
                Prosecutor · Defender · LLMStructuredCritic
                LLMArbitrationAdvisor · LLMCounterfactualAudit · Verifier (GVL)
                LLMEvidencePlanner · Evidence Acquisition fallback -> telemetry requests
Consensus:      Judge (EWAC-U) · Reliability Arbiter         -> Verdict / Abstain
Knowledge/RAG:  SOP Retriever · Ticket-History Retriever
Action:         LLM/SOP Planner · ProcedureFlow · Risk/Safety (HITL)
                sandbox ToolExecution · Validation
Blackboard:     shared TACG + Evidence store + debate transcript + execution trace
```

See [`docs/METHOD.md`](docs/METHOD.md) for the full research-method write-up, agent responsibilities, and rationale.
See [`docs/BAO_CAO.md`](docs/BAO_CAO.md) for the Vietnamese academic report (VDT2026 format).
See [`docs/TELCO_MARCO_PAPER.tex`](docs/TELCO_MARCO_PAPER.tex) for a two-column scientific-paper LaTeX version.
See [`docs/SOTA_DEFENSE_CARD.md`](docs/SOTA_DEFENSE_CARD.md) for a concise SOTA/defense cheat sheet.

---

## Quickstart

```bash
# no dependencies required for the core system (Python 3.9+)
python3 -m telco_marco.cli list                          # list demo scenarios
python3 -m telco_marco.cli run --scenario 0              # run one incident end-to-end
python3 -m telco_marco.cli run --scenario 0 --html /tmp/report.html   # HTML report
python3 -m telco_marco.cli run --scenario 0 --viz /tmp/tacg.png       # render the TACG
python3 -m telco_marco.cli export-planner-distill --output /tmp/planner_sft_rft.jsonl
python3 -m telco_marco.cli run --scenario 0 --debate                  # show debate transcript
python3 -m telco_marco.cli run --scenario 8 --llm-provider deepseek --llm-samples 3
python3 -m telco_marco.cli run --scenario 0 --require-approval        # HITL gate before remediation
python3 -m telco_marco.cli run --incident-file scenarios/dns_incident.json  # external JSON
python3 -m telco_marco.cli llm-check                                  # one API smoke test
python3 -m telco_marco.cli evaluate --trials 40                       # benchmark vs baselines
python3 -m telco_marco.cli evaluate --trials 40 --noise hard          # hard composite noise
python3 -m telco_marco.cli evaluate-active --trials 40                # delayed telemetry recovery
python3 -m telco_marco.cli evaluate-risk --trials 60                  # risk-coverage curve
python3 -m telco_marco.cli evaluate-risk-control --cal-trials 60 --test-trials 60
python3 -m telco_marco.cli evaluate-risk-bound --cal-trials 60 --test-trials 60
python3 -m telco_marco.cli evaluate-concurrent --trials 20             # concurrent-fault safety
python3 -m telco_marco.cli evaluate-sota-readiness --trials 9 --output /tmp/sota.json
python3 -m telco_marco.cli evaluate-sota-ablation --trials 30 --output /tmp/sota_ablation.json
python3 -m telco_marco.cli export-demo-bundle --output-dir /tmp/telco_marco_bundle  # open index.html + METHOD_CARD.md
python3 -m telco_marco.cli evaluate-llm --trials 9 --noise missing_root  # real-LLM baseline
python3 -m telco_marco.cli benchmark-export --output /tmp/benchmark.jsonl --trials 60
python3 -m telco_marco.cli evaluate-dataset --dataset /tmp/benchmark.jsonl --output /tmp/results.json
python3 -m telco_marco.cli evaluate-dataset --dataset /tmp/benchmark.jsonl \
  --include-baselines pc_causal,multi_source_baro,torai \
  --output /tmp/baselines.json
# add --predictions external-method.jsonl to score case-aligned SOTA outputs
python3 -m telco_marco.cli import-rcaeval \
  --source /path/to/rcaeval-data \
  --systems RE1-OB,RE1-SS,RE1-TT,RE2-OB,RE2-SS,RE2-TT,RE3-OB,RE3-SS,RE3-TT \
  --output /tmp/rcaeval-all.jsonl \
  --baro-predictions /tmp/rcaeval-baselines/baro-public.jsonl \
  --baseline-output-dir /tmp/rcaeval-baselines
PYTHONPATH=$PWD:/tmp/RCAEval /tmp/rcaeval-venv/bin/python scripts/run_rcaeval_official.py \
  --rcaeval-source /tmp/RCAEval \
  --dataset-root /path/to/rcaeval-data \
  --benchmark /tmp/rcaeval-all.jsonl \
  --split test \
  --methods baro \
  --workers 8 \
  --output-dir /tmp/rcaeval-official-baro
python3 -m telco_marco.cli evaluate-dataset \
  --dataset /tmp/rcaeval-all.jsonl \
  --split test \
  --include-baselines multi_source_baro,pc_causal,rcd_or_pc,torai \
  --predictions /tmp/rcaeval-official-baro/rcaeval_baro.jsonl \
  --predictions /tmp/rcaeval-baselines/multi_source_baro_public.jsonl \
  --bootstrap-samples 1000 \
  --output /tmp/rcaeval-results.json
python3 -m telco_marco.cli evaluate-llm-matrix \
  --dataset /tmp/rcaeval-all.jsonl \
  --providers openai:gpt-4o-mini,deepseek:deepseek-v4-pro \
  --case-limit 30 \
  --pricing-file /tmp/llm-pricing.json \
  --output /tmp/llm-matrix.json
python3 -m telco_marco.cli validate-case-study \
  --case-study examples/telco_case_study.redacted.example.json \
  --output /tmp/telco-case-study-validation.json
python3 scripts/audit_paper_artifacts.py                            # verify paper numbers match JSON artifacts
python3 -m telco_marco.ablation --trials 40 --noise hard              # component ablation study
TELCO_MARCO_LLM=mock python3 -m pytest -q                            # run tests
```

### Optional web demo (Streamlit)
```bash
pip install streamlit          # not bundled; UI embeds the TACG SVG + debate transcript
streamlit run telco_marco/ui/app.py
```

### Optional real LLM backends

Install the shared OpenAI-compatible SDK and `.env` loader:

```bash
pip install -e '.[llm]'
cp .env.example .env
```

Put one provider configuration in the local `.env` file. The file is ignored by
Git and must never be committed:

```bash
# OpenAI
TELCO_MARCO_LLM=openai
TELCO_MARCO_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-...

# Or DeepSeek. The provider default is deepseek-v4-pro with thinking enabled
# and reasoning_effort=max; the model line is optional unless overriding.
TELCO_MARCO_LLM=deepseek
TELCO_MARCO_MODEL=deepseek-v4-pro
DEEPSEEK_API_KEY=sk-...
```

Environment variables set by the operating system take precedence over `.env`.
You can also choose the provider/model for an individual CLI run:

```bash
python3 -m telco_marco.cli run --scenario 0 --debate \
  --llm-provider openai --llm-model gpt-4o-mini

python3 -m telco_marco.cli run --scenario 0 --debate \
  --llm-provider deepseek --llm-model deepseek-v4-pro
```

For a connection smoke test, run either command above after adding the matching
API key. A missing key or unknown provider produces a configuration error.
Without provider configuration, TELCO-MARCO continues to use the offline
deterministic `mock` backend.

The dedicated smoke test makes exactly one lightweight request and never prints
the API key:

```bash
python3 -m telco_marco.cli llm-check
```

External FM/PM/CMDB payloads can use the canonical `DictAdapter` JSON shape:

```bash
python3 -m telco_marco.cli run \
  --incident-file scenarios/dns_incident.json --debate
```

`--incident-file` and `--scenario` are mutually exclusive. External incidents
without evaluation labels omit ground-truth and accuracy fields from text and
HTML reports. When a real provider is selected, any LLM authentication, network,
rate-limit, or model error stops the CLI with a non-zero exit code.

---

## Demo scenarios (9 fault classes)
| # | Scenario | True root | Fault class |
|---|----------|-----------|-------------|
| 0 | Transport link A failure cascading to gNodeB-1 cells | `TR-LINK-A` | transport_link_failure |
| 1 | Single cell outage on gNodeB-2 | `CELL-201` | cell_outage |
| 2 | AMF overload causing registration failures | `CORE-AMF1` | core_nf_overload |
| 3 | PRB congestion on gNodeB-2 | `RAN-GNB2` | prb_congestion |
| 4 | Fibre cut on transport link B | `TR-LINK-B` | fibre_cut |
| 5 | Hub site power outage cascading across domains | `TR-HUB1` | power_outage |
| 6 | Config error on gNodeB-1 after change window | `RAN-GNB1` | config_error |
| 7 | NG signalling failure at AMF | `CORE-AMF1` | s1_ng_signalling_failure |
| 8 | Core DNS resolution failure | `CORE-DNS1` | dns_resolution_failure |

A synthetic generator injects a root fault, propagates it downstream (alarm
storms, KPI drops, logs), and adds **distractor "red-herring" hotspots** to test
robustness. **Eight noise models** (and a `hard` composite that combines them)
stress the system with red-herring hotspots, KPI jitter, stale alarms, **dropped
alarms (telemetry loss), duplicate storms (flapping), and clock skew (NTP desync)**.
Ground-truth labels enable quantitative evaluation, but the runtime never reads
them (see "No data leakage" below).

---

## Representative results (mock backend, deterministic, reproducible)

All numbers below are reproducible from the CLI at the given seed. We report
**only what runs in this repo**; we do not claim public-dataset scores that were
not executed here (see "Scope" below).

### Accuracy on the simulator — with an honest baseline

The table includes `oracle_signature`, a ~30-line baseline that only looks up the
fault-signature table (alarm type + log similarity). This is the most important
honesty check (`evaluate --trials 30 --seed 7`):

```
method                  root_acc   fault_acc
--------------------------------------------
single_agent                0.0%        3.3%   # most-alarm heuristic, misled by storms
single_agent_rag            0.0%       60.0%   # + retrieval recovers fault class only
flat_majority_vote         50.0%       50.0%   # domain votes, no causal reasoning
oracle_signature          100.0%      100.0%   # trivial signature lookup
telco_marco               100.0%      100.0%   # TACG + EWAC-U + GVL
```

**Honest reading:** on standard scenarios (including hard noise), TELCO-MARCO hits
100% — but so does a trivial signature lookup. The generator and the verifier
share the same `FAULT_PROFILES` table and each fault class has a unique root
signature, so the benchmark is signature-solvable. **100% accuracy here is NOT
evidence that the multi-agent design beats a lookup.** The real value is the
safety behaviour below, where the lookup collapses.

Calibration (full method): mean confidence when CORRECT ≈ 0.87, when WRONG = 0.00.

### The real contribution: selective safety (these discriminate)

**Selective risk-coverage** on `mixed_safety` (hard noise + missing-root-alarm +
missing-root-evidence; `evaluate-risk --trials 45 --seed 7`):

```
policy           tau   coverage    risk   precision   unsafe
------------------------------------------------------------
score_only      0.35     80.0%    16.7%      83.3%     13.3%
ewac_u_gated    0.35     66.7%     0.0%     100.0%      0.0%
```

The EWAC-U gates trade some coverage for **0% unsafe acceptance**; a score-only
policy accepts wrong roots 13–17% of the time.

**Statistical risk-bound** (Clopper–Pearson, calibration/test split, cal=test=45,
seed=7): selects `tau=0.35` with empirical risk 0% and a 95% one-sided upper
bound of 9.5% (under a 10% budget); the held-out split keeps 66.7% coverage,
100% precision, 0% unsafe acceptance.

**Gate ablation** on the hardest tier (`missing_root_evidence`, both root alarm
and root ERROR log removed, N=30;
`python3 -m telco_marco.ablation --trials 30 --seed 7 --noise missing_root_evidence`):

```
config                              wrong-accept
------------------------------------------------
full gates                                  0%      # abstains, requests telemetry
no verification + no uncertainty gate      30%      # accepts wrong downstream root
```

This is the quantitative core: the verification + uncertainty gates prevent 30%
unsafe acceptances when decisive root evidence is missing.

**Active acquisition** (`evaluate-active --trials 15 --seed 7`): starting from a
missing-root-evidence incident, the system abstains, uses TACG topology to query
the right node, the provider releases the delayed root alarm, and re-diagnosis
recovers the true root — 100% recovery, 0% unsafe. The loop is not circular: the
provider only returns data for the node actually requested.

**Concurrent faults** (`evaluate-concurrent --trials 20 --seed 7`): two
independent roots per incident → 100% exact root-set, 100% safe escalation, 0%
unsafe single-root acceptance.

### Public RCAEval RE1/RE2/RE3 result

The repo imports all 9 public RCAEval datasets into the same label-isolated JSONL
protocol: 735 cases total, with 468 held-out test cases. Official RCAEval BARO
was reproduced case-aligned from commit `5e96b70` with 468/468 predictions and
0 failures.

On the held-out split, TELCO-MARCO reaches **60.5% root / 40.6% fault / 30.6%
root+fault** with **3.6% coverage** and **0.9% unsafe auto**. Official BARO
reaches **49.8% / 40.2% / 27.1%** with 100% coverage and 50.2% unsafe auto.
PC-causal reaches **71.2% root** but has 28.8% unsafe auto. The supported claim
is therefore selective-safety trade-off and root-accuracy gain over official
BARO, not broad SOTA dominance. The main artifact is
`artifacts/rcaeval-official-baro-test-results.json`.

---


---

## Repository layout
```
telco_marco/
  core/        schemas, TACG, blackboard, EDGAR orchestrator, reports, visualize
  agents/      perception, reasoning, debate, consensus (EWAC), expert arbiter, action
  data/        network topology, synthetic generator, noise models, SOP/ticket KB, telemetry adapters
  llm/         pluggable backend (MockLLM | OpenAI-compatible OpenAI/DeepSeek)
  ui/          Streamlit demo app
  benchmark.py / baselines.py / evaluation.py / ablation.py / cli.py
tests/         unit and integration tests for agents, RCAEval import, CLI, LLM metering
```

## Extending toward production
- Replace the synthetic generator with live FM/PM feeds; ingest real CMDB/topology.
- Swap the token-overlap retriever for a vector store (embeddings) for SOPs/tickets.
- Learn TACG edge weights from historical tickets (causal discovery) or Neo4j.
- Replace simulated remediation with sandboxed/approved execution + real recovery checks.
- Tune EWAC weights and acceptance thresholds (τ, δ) per operator risk policy.
- Add case-aligned official/published prediction files beyond official BARO and
  an anonymized telco case study. The real GPT-4o-mini/DeepSeek matrix is now
  recorded at `artifacts/llm-matrix.json` for the diagnosis/GVL single-iteration
  profile; the remaining public blocker manifest is
  `artifacts/telco-case-study.pending.json`. Use
  `examples/llm-pricing.template.json` as the pricing-file shape, but replace
  the zero values with current provider pricing before running.

## Limitations
Depends on data quality (alarm completeness, accurate topology). When decisive
telemetry is unavailable, the method safely abstains but cannot localize the
root until new evidence arrives. Synthetic data approximates but does not fully
capture real-world noise (sim-to-real gap).
Multi-round debate adds LLM cost/latency at scale. Real remediation requires
rigorous HITL + rollback.
