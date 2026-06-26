# 🛰️ TELCO-MARCO

**Telecom Multi-Agent Reasoning & Consensus Orchestration** — a runnable research
prototype of a multi-agent system for telecommunication network **incident
troubleshooting** and **root-cause analysis (RCA)**.

> Research method: *Topology-aware causal reasoning + evidence-weighted adversarial
> consensus + grounded verification*, driven by an **EDGAR** loop
> (**E**vidence → **D**iagnosis → **G**rounded **A**rbitration → **R**emediation).

The prototype runs **fully offline with no API key** (deterministic mock LLM
backend), and can optionally use a real OpenAI-compatible LLM.

---

## Why this design

Specialized agents collaborate over a shared **Topology-Aware Causal Graph (TACG)**.
Each candidate root cause is a *falsifiable, evidence-grounded hypothesis*.
Disagreements are resolved by an **Evidence-Weighted Adversarial Consensus (EWAC)**
("Prosecutor / Defender / Judge") rather than naïve voting, and every hypothesis
must pass a **Grounded Verification Layer (GVL)** before acceptance — directly
attacking LLM hallucination.

### Four novel pillars
1. **TACG** — fuses topology + alarms + KPIs + logs; constrains the hypothesis
   search space and enforces causal plausibility (coverage + parsimony/specificity).
2. **EWAC-U** — uncertainty-aware confidence
   `C(H) = [w₁E + w₂S + w₃G + w₄P + w₅T + w₆K − w₇R − w₈(1−V) − w₉U] / Z`
   (Evidence strength, cross-modality corroboration, causal consistency G,
   historical Prior, Temporal precedence, counterfactual propagation K,
   Rebuttal penalty, Verification gate V, explicit Uncertainty U).
   Acceptance requires `verified ∧ U≤Umax ∧ margin≥δ ∧ conf≥τ`.
3. **GVL + Active Evidence Acquisition** — fault-signature-aware verification,
   evidence-or-abstain, cross-modal corroboration, causal propagation checks,
   and ranked telemetry requests when observations are missing.
4. **Calibration-only Shortlist Reranker + Reliability-Calibrated Expert
   Arbiter** — reselects among TELCO-MARCO's top-k metric candidates using
   calibration buckets (`source_root_fault`, `source_root`, `source_rank`), then
   learns which diagnostic expert/tool is reliable for a source/domain,
   predicted root, and confidence bucket from calibration/history while
   preserving the same blackboard trace and safety gates.

### Key design decisions (improved prototype)
- **No data leakage:** the Validation agent checks post-remediation observable
  state (alarm clearance, KPI recovery) without reading ground-truth labels.
- **Per-step HITL approval:** each remediation step carries an approval state
  (`auto`/`pending`/`approved`/`rejected`); high-risk steps are gated until a
  human approves. Use `--require-approval` on CLI to enable.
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
- **Active LLM reasoning:** with a real backend, `LLMHypothesisAgent` proposes
  extra hypotheses via structured JSON — but each must cite ≥2 real evidence IDs
  and still passes through the Verifier (no invented facts). No-op with MockLLM.
- **Production data seam:** `TelemetryAdapter`/`DictAdapter` ingest FM/PM/CMDB
  JSON through the same EDGAR orchestrator.
- **Public benchmark bridge:** `import-rcaeval` maps public RCAEval RE1
  Online Boutique, Sock Shop, and Train Ticket metric-only datasets into the same
  label-isolated JSONL protocol and exports a BARO-compatible public baseline
  prediction file.

### Incident-handling alignment

TELCO-MARCO is positioned as a NOC/telco-operation copilot, not just a root-label
classifier:

| NOC workflow need | TELCO-MARCO mechanism | Operator-facing output |
|---|---|---|
| Ingest heterogeneous telemetry | Alarm/KPI/Log/Topology agents + typed Evidence | Evidence IDs with source, node, timestamp, modality |
| Localize the causal root | TACG + Causal Analyst + Hypothesis Generator | Ranked root-cause hypotheses with causal paths |
| Avoid unsafe automation | Prosecutor/Defender/Verifier + EWAC-U gates | Verdict: accept/abstain, confidence, uncertainty, rationale |
| Handle missing telemetry | Evidence Acquisition Agent | Ranked `InformationRequest`s for FM/PM/log/topology data |
| Support remediation | SOP Retriever + Planner + Risk/HITL + Validation | Action plan, rollback, approval state, recovery check |

---

## Architecture

```
Orchestration:  Coordinator / EDGAR state machine
Perception:     Alarm · KPI · Log · Topology agents       -> typed Evidence
Reasoning:      Causal Analyst · Hypothesis Generator
                Prosecutor · Defender · Verifier (GVL)
                Evidence Acquisition Agent                  -> telemetry requests
Consensus:      Judge (EWAC-U) · Reliability Arbiter         -> Verdict / Abstain
Knowledge/RAG:  SOP Retriever · Ticket-History Retriever
Action:         Remediation Planner · Risk/Safety (HITL) · Validation
Blackboard:     shared TACG + Evidence store + debate transcript + auditable trace
```

See [`docs/METHOD.md`](docs/METHOD.md) for the full research-method write-up, agent responsibilities, and rationale.
See [`docs/BAO_CAO.md`](docs/BAO_CAO.md) for the Vietnamese academic report (VDT2026 format).

---

## Quickstart

```bash
# no dependencies required for the core system (Python 3.9+)
python3 -m telco_marco.cli list                          # list demo scenarios
python3 -m telco_marco.cli run --scenario 0              # run one incident end-to-end
python3 -m telco_marco.cli run --scenario 0 --html /tmp/report.html   # HTML report
python3 -m telco_marco.cli run --scenario 0 --viz /tmp/tacg.png       # render the TACG
python3 -m telco_marco.cli run --scenario 0 --debate                  # show debate transcript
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
python3 -m telco_marco.cli evaluate-llm --trials 9 --noise missing_root  # real-LLM baseline
python3 -m telco_marco.cli benchmark-export --output /tmp/benchmark.jsonl --trials 60
python3 -m telco_marco.cli evaluate-dataset --dataset /tmp/benchmark.jsonl --output /tmp/results.json
# add --predictions external-method.jsonl to score case-aligned SOTA outputs
python3 -m telco_marco.cli import-rcaeval \
  --source /path/to/rcaeval-data \
  --systems RE1-OB,RE1-SS,RE1-TT \
  --output /tmp/re1-ob-ss-tt.jsonl \
  --baro-predictions /tmp/baro-ob-ss-tt.jsonl
python3 -m telco_marco.cli evaluate-dataset \
  --dataset /tmp/re1-ob-ss-tt.jsonl \
  --split test \
  --predictions /tmp/baro-ob-ss-tt.jsonl \
  --bootstrap-samples 10000 \
  --output /tmp/re1-ob-ss-tt-results.json
python3 -m telco_marco.cli evaluate-calibrated-arbiter \
  --dataset /tmp/re1-ob-ss-tt.jsonl \
  --predictions /tmp/baro-ob-ss-tt.jsonl \
  --bootstrap-samples 10000 \
  --output /tmp/re1-ob-ss-tt-arbiter.json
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

# Or DeepSeek
TELCO_MARCO_LLM=deepseek
TELCO_MARCO_MODEL=deepseek-v4-flash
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

### Public RCAEval RE1 metric-only result

The repo ships an **RCAEval RE1 adapter + label-isolated JSONL benchmark
protocol + a BARO-compatible metric expert**. On public RE1 OB+SS+TT held-out
test cases, a calibration-CV-selected TELCO shortlist reranker reaches
**86.2% root accuracy**; the reliability-calibrated arbiter then reaches **88.0% root
accuracy** versus **73.3%** for BARO-compatible predictions and **75.6%** for
base TELCO-MARCO. The gain over BARO-compatible is +14.7 pp with paired
bootstrap CI `[8.9, 20.4]` pp and exact McNemar p≈1.96e-6. This is still a
scoped claim: RE1 metric-only, BARO-compatible baseline, not all RCAEval suites
or operator data.

The arbiter treats zero confidence from external predictions as **missing
confidence**, not as a meaningful confidence bucket. This prevents uncalibrated
placeholder scores from dominating source/root reliability.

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
tests/         test suite (79 test functions across 5 files)
```

## Extending toward production
- Replace the synthetic generator with live FM/PM feeds; ingest real CMDB/topology.
- Swap the token-overlap retriever for a vector store (embeddings) for SOPs/tickets.
- Learn TACG edge weights from historical tickets (causal discovery) or Neo4j.
- Replace simulated remediation with sandboxed/approved execution + real recovery checks.
- Tune EWAC weights and acceptance thresholds (τ, δ) per operator risk policy.
- Extend the public benchmark bridge from RCAEval RE1 metric-only to RE2/RE3
  multi-source suites and add more RCAEval/published baseline prediction files.

## Limitations
Depends on data quality (alarm completeness, accurate topology). When decisive
telemetry is unavailable, the method safely abstains but cannot localize the
root until new evidence arrives. Synthetic data approximates but does not fully
capture real-world noise (sim-to-real gap).
Multi-round debate adds LLM cost/latency at scale. Real remediation requires
rigorous HITL + rollback.
