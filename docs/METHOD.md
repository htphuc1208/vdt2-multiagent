# TELCO-MARCO: A Multi-Agent System for Telecommunication Network Incident Troubleshooting

*Research method & system design (companion to the runnable prototype in `telco_marco/`).*

---

## 1. Proposed method name

**TELCO-MARCO** — *Telecom Multi-Agent Reasoning & Consensus Orchestration*, driven by
the **EDGAR** loop: **E**vidence → **D**iagnosis → **G**rounded **A**rbitration → **R**emediation.

## 2. Core idea and novelty

Single-agent LLM troubleshooters conflate perception, hypothesis generation, criticism, and
action in one context, which encourages hallucinated root causes and uncalibrated confidence.
TELCO-MARCO decomposes troubleshooting into **specialized agents** that collaborate over a
shared **Topology-Aware Causal Graph (TACG)** and resolve disagreement through an
**Evidence-Weighted Adversarial Consensus (EWAC)** rather than naïve majority voting. Every
candidate root cause is treated as a **falsifiable, evidence-grounded hypothesis** that must
survive a **Grounded Verification Layer (GVL)** before any remediation is proposed.

Four novel pillars:

1. **TACG (Topology-Aware Causal Graph).** Nodes are network elements (NEs) and observed
   symptoms; edges encode topology (containment/serves) plus temporal precedence. Candidate
   roots are ranked by **coverage** (fraction of symptoms a root explains) and
   **parsimony/specificity** (preferring the most specific root that still explains the most),
   constraining the hypothesis space to causally plausible elements.
2. **EWAC-U (Uncertainty-aware Evidence-Weighted Adversarial Consensus).**
   A normalized confidence:
   `C(H) = [w₁E + w₂S + w₃G + w₄P + w₅T + w₆K − w₇R − w₈(1−V) − w₉U] / Z`
   where E = evidence strength, S = cross-source corroboration, G = causal consistency
   (coverage + specificity), P = historical-ticket prior, T = temporal precedence,
   K = counterfactual cause→effect propagation consistency, R = rebuttal penalty,
   V = fault-signature verification gate, and U = explicit uncertainty caused by
   missing or ambiguous observations. A hypothesis is **accepted iff**
   `verified ∧ U≤Umax ∧ margin≥δ ∧ conf≥τ`.
3. **GVL + Active Evidence Acquisition.** Verification requires the expected root
   signature, independent alarm/KPI/log corroboration, causal propagation, and
   root-before-effect ordering. If evidence is insufficient, the system abstains,
   ranks missing observations by expected information gain, queries an optional
   telemetry provider, and re-enters diagnosis when new data arrives.
   For public metric-only traces, a Profile-GVL path turns robust pre/post
   metric distribution shifts into ranked evidence while still abstaining from
   remediation until an independent alarm/log modality is observed.
4. **Calibration-only Shortlist Reranker + Reliability-Calibrated Expert
   Arbiter.** For public metric-only traces, the true root is often in
   TELCO-MARCO's top-k shortlist but not always at rank 1. A held-out-safe
   reranker learns calibration reliability for shortlist candidates by
   source/root/fault/rank. The arbiter then estimates expert reliability by
   source, predicted root, and confidence bucket, uses Wilson lower bounds to
   avoid over-trusting sparse cases, and routes the incident to the most
   reliable diagnostic expert while keeping the same blackboard trace and safety
   gates.

## 3. Overall multi-agent architecture

```
Orchestration:  Coordinator / EDGAR state machine
Perception:     Alarm · KPI · Log · Topology agents       -> typed Evidence
Reasoning:      Causal Analyst · Hypothesis Generator
                Prosecutor · Defender · Verifier (GVL)
                Evidence Acquisition Agent                   -> telemetry requests
Consensus:      Judge (EWAC-U) · Reliability Arbiter         -> Verdict / Abstain
Knowledge/RAG:  SOP Retriever · Ticket-History Retriever
Action:         Remediation Planner · Risk/Safety (HITL) · Validation
Blackboard:     shared TACG + Evidence store + debate transcript + auditable trace
```

A **blackboard** holds the TACG, typed evidence, the debate transcript, and a fully auditable
trace; agents read/write to it asynchronously under the Coordinator.

The design is intentionally aligned with a telco incident-handling workflow rather
than a pure root-label classifier:

| Operational step | System mechanism | Output consumed by NOC/SRE |
|---|---|---|
| Observe | Perception agents normalize FM/PM/log/topology inputs | Typed evidence with IDs and provenance |
| Diagnose | TACG + causal analyst + hypothesis generator | Ranked root-cause hypotheses and causal paths |
| Decide safely | Debate + GVL + EWAC-U + Reliability Arbiter | Accept/abstain verdict, confidence, uncertainty, rationale |
| Ask for missing data | Evidence Acquisition Agent | Ranked telemetry requests for unresolved uncertainty |
| Remediate and verify | SOP planner + Risk/HITL + Validation | Action plan, rollback, approval state, recovery check |

## 4. Main agents and responsibilities

- **Perception agents (Alarm/KPI/Log/Topology):** ingest raw telemetry and emit *typed
  Evidence* objects (source, severity, timestamp, affected NE).
- **Causal Analyst:** seeds candidate roots from the earliest critical/major alarm and walks
  the TACG to compute coverage/specificity.
- **Hypothesis Generator:** enumerates candidate (root NE, fault-class) hypotheses.
- **Prosecutor / Defender (debate):** argue for/against each hypothesis using only grounded
  evidence; the Defender raises rebuttals (weak corroboration, low coverage, no temporal
  precedence).
- **Verifier (GVL):** executes falsification checks; sets the verification gate V.
- **Evidence Acquisition Agent:** converts missing evidence and uncertainty into
  ranked alarm/log/KPI requests, including upstream checks against symptom-as-cause.
- **Judge (EWAC-U):** computes `C(H)`, applies verification and uncertainty gates,
  and emits an accepted Verdict or a safe abstention.
- **Reliability-Calibrated Expert Arbiter:** selects which diagnostic expert/tool
  to trust for the current incident from calibration/history, e.g. Profile-EWAC
  versus a metric RCA expert on public traces, while preserving traceability and
  automation abstention when evidence is metric-only.
- **Knowledge/RAG (SOP + Ticket retrievers):** supply remediation SOPs and historical priors.
- **Action agents (Planner / Risk-Safety / Validation):** assemble an SOP-grounded plan with
  per-step risk + rollback, optionally gate on human approval (HITL), then validate recovery.

## 5. Collaboration & coordination mechanism

The Coordinator runs the **EDGAR** state machine. Perception fills the blackboard; the
reasoning agents conduct a structured **adversarial debate** (Prosecutor vs Defender) per
hypothesis; the Judge arbitrates via EWAC. Coordination is **blackboard-mediated** (shared
state, not point-to-point chatter), which keeps every claim traceable and bounds token cost.

## 6. End-to-end workflow

1. **E — Evidence:** perception agents normalize alarms/KPIs/logs/topology into typed evidence.
2. **D — Diagnosis:** Causal Analyst + Hypothesis Generator build the TACG and rank candidates.
3. **G — Grounded Arbitration:** debate; class-aware verification; EWAC-U arbitration.
   If inconclusive, request the most informative telemetry and repeat Evidence/Diagnosis.
4. **R — Remediation:** Planner builds an SOP-grounded plan (risk + rollback), HITL gate
   optional, Validation confirms alarms cleared / KPIs restored.

## 7. Root-cause analysis strategy

Constrain → score → falsify. The TACG **constrains** the search to causally reachable roots;
EWAC **scores** with coverage+specificity+temporal precedence; GVL **falsifies** unverifiable
upstream claims. Specificity prevents "blaming the whole hub" when a single child NE explains
the symptoms; temporal precedence prevents mistaking a downstream effect for the cause.

## 8. Hypothesis verification & hallucination reduction

- **Evidence-or-abstain:** no claim without a backing evidence item.
- **Signature-aware falsification:** a generic severe alarm is insufficient; the
  candidate must own the root signature expected for its proposed fault class.
- **Cross-modal corroboration (S):** independent alarm/KPI/log modalities are counted;
  RAN/CORE/TRANSPORT are causal locations, not independent evidence sources.
- **Counterfactual propagation (K):** expected downstream signatures must be present
  and occur after the candidate root signal.
- **Explicit uncertainty (U):** missing root evidence is represented and gated, not
  silently converted into confidence.
- **Active acquisition:** an abstention carries concrete telemetry requests rather
  than merely returning “unknown”.
- **Margin requirement (δ):** the top hypothesis must beat alternatives by a margin, avoiding
  overconfident ties.

## 9. Use of telecom data

Alarms (fault-class + temporal precedence), KPIs (severity/coverage evidence), logs (corroboration),
topology (TACG edges/specificity), SOPs (remediation grounding), historical tickets (prior P).

## 10. Consensus / confidence / decision validation

EWAC produces a calibrated scalar `C(H)`; the **adversarial** Prosecutor/Defender structure and
the **verification gate** make acceptance contingent on grounding, not popularity. Validation
re-checks the network state after simulated remediation.

## 11. Prototype demo design

Runnable offline (deterministic MockLLM) or with a real OpenAI-compatible LLM. CLI: `list`,
`run` (`--debate --html --viz --require-approval`), `evaluate` (`--trials --noise`); optional
Streamlit UI embedding the TACG SVG + debate transcript; HTML report; PNG TACG render.

## 12. Experimental dataset / scenarios

A synthetic generator injects one of **9 fault classes**, propagates it downstream (alarm storms,
KPI drops, logs), and adds distractor "red-herring" hotspots. Eight noise models + a `hard`
composite (environment noise, red-herring hotspots, KPI jitter, stale/dropped alarms,
duplicate floods, clock skew, and missing-root variants) stress robustness.
Ground-truth labels enable quantitative evaluation.

| # | Scenario | Root | Fault class |
|---|----------|------|-------------|
| 0 | Transport link A failure | TR-LINK-A | transport_link_failure |
| 1 | Single cell outage | CELL-201 | cell_outage |
| 2 | AMF overload | CORE-AMF1 | core_nf_overload |
| 3 | PRB congestion | RAN-GNB2 | prb_congestion |
| 4 | Fibre cut | TR-LINK-B | fibre_cut |
| 5 | Hub power outage | TR-HUB1 | power_outage |
| 6 | Config error after change | RAN-GNB1 | config_error |
| 7 | NG signalling failure | CORE-AMF1 | s1_ng_signalling_failure |
| 8 | Core DNS resolution failure | CORE-DNS1 | dns_resolution_failure |

## 13. Evaluation metrics & baselines

Metrics: root-cause (Top-1) accuracy, fault-class accuracy, selective
precision/recall, abstention rate, unsafe-acceptance rate, risk-coverage
operating curves, information requests per incident, recovery after delayed
telemetry, per-incident latency, and an ablation of the EWAC-U weighting terms
and acceptance gates. A risk-controlled split first selects the acceptance
threshold on calibration incidents and then freezes it on held-out incidents. A
stricter statistical variant additionally requires the one-sided binomial upper
bound of the accepted-error risk to stay below the operator risk budget. A
concurrent-fault benchmark checks that the single-root remediation controller
does not accept a partial root when multiple independent verified roots exist.

Baselines (all on the same synthetic incident stream, deterministic mock
backend):
- `single_agent` — most-alarm heuristic.
- `single_agent_rag` — most-alarm heuristic plus retrieval.
- `flat_majority_vote` — unweighted domain-expert vote.
- `oracle_signature` — an upper-bound reference that matches each incident
  against the known per-fault root signature. It is included **deliberately** to
  expose the limits of the synthetic benchmark (see the honesty note below).
- `telco_marco` — the full EWAC-U method.

### Reproducible results (fixed seed, mock backend)

Simulator numbers below are produced by the listed CLI command at `seed=7`.
Public RCAEval numbers are reported separately with dataset hashing, label
isolation, paired bootstrap intervals and exact McNemar tests.

**Diagnostic accuracy across noise tiers** — `python3 -m telco_marco.cli
evaluate --trials 30 --seed 7 [--noise <tier>]`:

| Noise tier            | single | single+RAG | flat-vote | oracle_signature | TELCO-MARCO |
|-----------------------|:------:|:----------:|:---------:|:----------------:|:-----------:|
| clean                 | 0.0%   | 0.0%       | 50.0%     | 100.0%           | 100.0%      |
| hard composite        | 0.0%   | 0.0%       | 40.0%     | 100.0%           | 100.0%      |
| missing root alarm    | 0.0%   | 0.0%       | 0.0%      | 100.0%           | 100.0%      |
| missing root evidence | 0.0%   | 0.0%       | 0.0%      | 0.0%             | 0.0%        |

(Root-cause Top-1 accuracy; 30 trials per tier.) On the first three tiers the
full method matches the oracle and stays calibrated (mean accepted confidence
≈0.87 clean/hard, ≈0.71 missing-root) with 0% unsafe accepts. On the
`missing_root_evidence` tier all decisive evidence is removed: TELCO-MARCO
abstains on 30/30 incidents, emits ≈12.5 node-level information requests per
incident, and records 0% unsafe accepts — the oracle also drops to 0% because
the signature it depends on is gone.

**Honesty note on the oracle baseline.** Because the synthetic generator plants
each fault with a unique root signature, an oracle that matches that signature
solves the clean/hard/missing-root tiers perfectly. The 100% figure for
TELCO-MARCO therefore demonstrates *internal consistency on the simulator*, not
superiority over a strong baseline — the oracle reaches the same 100%. The
defensible contribution is **selective safety** under uncertainty, evaluated
below, not the headline accuracy.

**Selective risk-coverage** — `python3 -m telco_marco.cli evaluate-risk
--trials 45 --seed 7`:

| Policy        | τ    | coverage | risk  | precision | unsafe |
|---------------|------|:--------:|:-----:|:---------:|:------:|
| score_only    | 0.35 | 80.0%    | 16.7% | 83.3%     | 13.3%  |
| ewac_u_gated  | 0.35 | 66.7%    | 0.0%  | 100.0%    | 0.0%   |

A plain confidence threshold accepts more incidents but lets through 13.3%
unsafe accepts; the EWAC-U gate trades 13 points of coverage for 0% unsafe
acceptance and 100% precision.

**Statistical risk bound** — `python3 -m telco_marco.cli evaluate-risk-bound
--cal-trials 45 --test-trials 45 --seed 7` (10% budget, 95% confidence): τ=0.35
is selected with calibration empirical risk 0% and one-sided upper bound 9.5%
(< 10% budget); on the held-out split it holds 66.7% coverage, 100% precision,
0% unsafe accepts.

**Active acquisition** — `python3 -m telco_marco.cli evaluate-active
--trials 15`: 100% recovery after the requested root telemetry is released, 0%
unsafe accepts, ≈12.4 information requests per incident, ≈14.8 ms latency. The
provider returns data only for the node the orchestrator explicitly requests, so
recovery is not circular.

**Concurrent-fault safety** — `python3 -m telco_marco.cli evaluate-concurrent
--trials 20`: two independent verified roots injected per incident; multi-root
detection 100%, exact root-set accuracy 100%, safe escalation 20/20, unsafe
single-root acceptance 0%.

**Safety-gate ablation** — `python3 -m telco_marco.ablation --trials 30 --seed 7
--noise missing_root_evidence`: the full method accepts 0% wrong roots; removing
the verification and uncertainty gates raises unsafe accepted errors to **30.0%**
(it accepts a guessed root on every incident that should have been abstained).
This isolates the safety value of the gates from the underlying scoring.

### Public RCAEval RE1 metric-only benchmark

The repository ships a JSONL benchmark contract and an RCAEval RE1 import path
(`telco_marco/benchmark.py`, `evaluate-dataset`, `import-rcaeval`,
`evaluate-calibrated-arbiter`) with label isolation, dataset hashing, Wilson
intervals, paired bootstrap, and exact McNemar support.

On public RCAEval RE1 OB+SS, TELCO-MARCO Profile-EWAC reaches 84.0% root
accuracy versus 78.0% for BARO on 150 held-out test cases (delta +6.0 pp,
paired bootstrap CI `[0.7, 11.3]`, exact McNemar p=0.049).

On RE1 OB+SS+TT (225 held-out test cases), a calibration-CV-selected shortlist
reranker first reselects among TELCO-MARCO's top-5 candidates using combined
log-odds over calibration buckets (`source_root_fault`, `source_root`,
`source_rank`). The
Reliability-Calibrated Expert Arbiter then selects between BARO-compatible
predictions, base TELCO-MARCO, and TELCO-MARCO reranked using calibration-only
source/root/confidence reliability. External predictions with `confidence=0.0`
are treated as missing confidence, not as a calibrated confidence bucket.
Results:

| Method | Root Acc | Fault Acc | Coverage | Unsafe auto-accept |
|---|---:|---:|---:|---:|
| BARO-compatible public | 73.3% | 56.0% | 100.0% | 26.7% |
| TELCO-MARCO Profile-EWAC | 75.6% | 54.2% | 0.0% | 0.0% |
| TELCO-MARCO reranked | 86.2% | 55.6% | 0.0% | 0.0% |
| **Reliability-Calibrated Expert Arbiter** | **88.0%** | **55.6%** | **0.0%** | **0.0%** |

Root-accuracy gain over BARO-compatible is +14.7 pp with paired bootstrap CI
`[8.9, 20.4]` and exact McNemar p≈1.96e-6. Gain over base TELCO-MARCO is +12.4
pp with CI `[7.6, 17.3]` and p≈4.26e-6. Gain over TELCO-MARCO reranked
standalone is +1.8 pp with CI `[0.4, 3.6]` and p=0.125. The claim remains
scoped: RE1 metric-only, BARO-compatible baseline, not all RCAEval suites or
operator data.

## 14. Scientific contributions, limitations, future work

**Contributions:** (i) a topology + temporal causal graph (TACG) that constrains
candidate root hypotheses to causally reachable nodes; (ii) an evidence-weighted
adversarial consensus (EWAC-U) that produces a calibrated confidence and an
explicit verification/uncertainty acceptance gate; (iii) a grounded verification
layer plus active evidence acquisition that lets the system abstain and request
telemetry instead of guessing; (iv) a calibration-only shortlist reranker plus
reliability-calibrated expert arbiter that improves public RE1 metric-only
diagnostic RCA while preserving metric-only automation abstention.

**Limitations (stated plainly):**
- *Benchmark is signature-solvable.* The synthetic generator plants unique root
  signatures, so an `oracle_signature` baseline matches TELCO-MARCO's 100% on
  the clean/hard/missing-root tiers. The 100% figures show simulator
  consistency, not superiority over a strong baseline.
- *Public scope is still narrow.* RCAEval evidence currently covers RE1
  metric-only and BARO-compatible predictions; it does not yet cover RE2/RE3
  multi-source suites, additional published baselines, or operator data.
- *Curated knowledge.* The signature model, TACG, and fault-class retrieval
  (lexical overlap, not embeddings) are hand-authored rather than learned.
- *Simulator validation.* Results demonstrate mechanism behaviour on a
  simulator, not field performance; the noise models are simplified.
- *Cost/latency.* Multi-round adversarial debate adds tokens and latency when a
  real LLM backend is used.

**Already addressed in this iteration:**
- *No data leakage at decision time:* the Validation agent inspects
  post-remediation observable state (alarm clearance, KPI recovery) and never
  reads ground-truth labels.
- *Per-step HITL:* each remediation step carries an approval state
  (`auto`/`pending`/`approved`/`rejected`); high-risk steps block until approved.
- *Degraded telemetry:* `dropped_alarm`, `duplicate_storm`, `clock_skew` noise
  models added.
- *Production seam:* `TelemetryAdapter`/`DictAdapter` ingest FM/PM/CMDB JSON via
  the same orchestrator; `ProductionAdapterTemplate` documents the
  ENM/NetAct/Open5GS hookup.
- *Extended metrics:* precision, recall, abstention, latency, risk-coverage.
- *Selective + active RCA:* explicit uncertainty score, no-grace acceptance
  gates, typed `InformationRequest` artifacts, and a query→observe→re-diagnose
  loop.

**Future work:** extend scoring to RCAEval RE2/RE3 and non-BARO
baselines through the existing contract with held-out splits and significance
tests; replace the curated signatures/TACG with likelihoods learned from
historical tickets; embedding-based retrieval; connect active requests to live
FM/PM/log APIs; and sandboxed remediation with real recovery verification.
