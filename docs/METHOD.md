# TELCO-MARCO: A Multi-Agent System for Telecommunication Network Incident Troubleshooting

*Research method & system design (companion to the runnable prototype in `telco_marco/`).*

---

## 1. Proposed method name

**TELCO-MARCO** — *Telecom Multi-Agent Reasoning & Consensus Orchestration*, driven by
the **EDGAR** loop: **E**vidence → **D**iagnosis → **G**rounded **A**rbitration → **R**emediation.

## 2. Core idea and novelty

Single-agent LLM troubleshooters conflate perception, hypothesis generation, criticism, and
action in one context, which encourages hallucinated root causes and uncalibrated confidence.
TELCO-MARCO uses an **LLM-first but guardrail-bounded** design: a strong LLM is
allowed to do the creative diagnostic/planning work, while specialized agents
verify, audit, gate and execute the result over a shared **Topology-Aware Causal
Graph (TACG)**. Disagreement is resolved through **Evidence-Weighted
Adversarial Consensus (EWAC)** rather than naïve majority voting. Every candidate
root cause is treated as a **falsifiable, evidence-grounded hypothesis** that
must survive a **Grounded Verification Layer (GVL)** before any remediation is
proposed.
The method is framed as an **incident-handling copilot**, not a root-label
classifier: a diagnosis must either become a safe action/validation/handoff
artifact or an explicit abstention with concrete telemetry requests.

Five novel pillars:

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
3. **TimeAlignedObservationProfile + DiagnosticToolAudit + GVL.** A
   deterministic perception/tool layer fuses alarm/KPI/log evidence into
   time-aligned node profiles and exposes root-localization, fault-class,
   SOP-match and propagation/counterfactual tool outputs. Verification then
   requires the expected root
   signature, independent alarm/KPI/log corroboration, causal propagation, and
   root-before-effect ordering. If evidence is insufficient, the system abstains,
   ranks missing observations by expected information gain, queries an optional
   telemetry provider, and re-enters diagnosis when new data arrives.
   For public metric-only traces, a Profile-GVL path turns robust pre/post
   metric distribution shifts into ranked evidence while still abstaining from
   remediation until an independent alarm/log modality is observed.
4. **LLM-first observation/SOP planning + ProcedureFlow + ExecutionTrace + AgentChainAudit.**
   A real LLM now interprets the fused observation profile before diagnosis, so
   multimodal perception is not only score-based; node/evidence validation keeps
   the interpretation bounded.
   A real LLM can select/compose the SOP-grounded plan, but the action side is
   constrained by an executable SOP flow: preconditions must cite blackboard
   evidence, every remediation step must carry rollback and approval state, and
   validation is blocked if the procedure is not executable or no sandboxed
   `ExecutionTrace` exists. An LLM risk reviewer can only tighten gates by
   increasing risk, requiring HITL or blocking execution. The consensus side
   emits an mABC-style weighted
   specialist-agent audit over the top hypothesis, but each vote is derived from
   EWAC/GVL components and evidence refs. A simple robustness audit then
   drops/flips one specialist vote at a time and reports whether the support
   rate still clears the threshold.
5. **Calibration-only Shortlist Reranker + Reliability-Calibrated Expert
   Arbiter.** For public metric-only traces, the true root is often in
   TELCO-MARCO's top-k shortlist but not always at rank 1. A held-out-safe
   reranker learns calibration reliability for shortlist candidates by
   source/root/fault/rank. The arbiter then estimates expert reliability by
   source, predicted root, and confidence bucket, uses Wilson lower bounds to
   avoid over-trusting sparse cases, and routes the incident to the most
   reliable diagnostic expert while keeping the same blackboard trace and safety
   gates. A separate calibration-only fault-class corrector learns systematic
   metric-label confusions from calibration prediction patterns and can adjust
   the final fault label without changing the selected root or enabling
   automation.

## 3. Overall multi-agent architecture

```
Orchestration:  Coordinator / EDGAR state machine
Perception:     Alarm · KPI · Log · Topology · ObservationFusion · LLMObservationFusion
                                                              -> typed Evidence/profile
Reasoning:      LLMHypothesisAgent primary · LLMSelfConsistencyVote
                DiagnosticToolAgent · Causal/Hypothesis fallback
                Prosecutor · Defender · LLMStructuredCritic
                LLMArbitrationAdvisor · LLMCounterfactualAudit · Verifier (GVL)
                LLMEvidencePlanner · Evidence Acquisition fallback
                                                              -> telemetry requests
Consensus:      Judge (EWAC-U) · AgentChainAudit · Reliability Arbiter
                                                              -> Verdict / Abstain
Knowledge/RAG:  SOP Retriever · Ticket-History Retriever
Action:         LLM/SOP Planner · Risk/Safety + LLMRiskReviewer (HITL)
                ProcedureFlow
                sandbox ToolExecution · Validation
LLM Layer:      Observation interpretation · Primary diagnosis
                Self-consistency sampling · SOP planning · Risk review
                Tool routing · Debate renderer · NOC brief
Blackboard:     shared TACG + Evidence store + debate transcript + auditable trace
```

A **blackboard** holds the TACG, typed evidence, the debate transcript, and a fully auditable
trace; agents read/write to it asynchronously under the Coordinator.

The design is intentionally aligned with a telco incident-handling workflow rather
than a pure root-label classifier:

| Operational step | System mechanism | Output consumed by NOC/SRE |
|---|---|---|
| Observe | Perception agents normalize FM/PM/log/topology inputs | Typed evidence + time-aligned observation profile |
| Diagnose | LLMHypothesisAgent + TACG causal fallback | Ranked root-cause hypotheses and causal paths |
| Decide safely | Debate + GVL + EWAC-U + Reliability Arbiter | Accept/abstain verdict, confidence, uncertainty, rationale |
| Ask for missing data | Evidence Acquisition Agent | Ranked telemetry requests for unresolved uncertainty |
| Remediate and verify | LLM/SOP planner + ProcedureFlow + Risk/HITL + sandbox ExecutionTrace + Validation | Executable SOP flow, rollback, approval state, tool trace, recovery check |
| Hand off | LLM operator brief | NOC summary with evidence refs, next steps, and unresolved risks |

## 4. Main agents and responsibilities

- **Perception agents (Alarm/KPI/Log/Topology):** ingest raw telemetry and emit *typed
  Evidence* objects (source, severity, timestamp, affected NE).
- **ObservationFusion agent:** builds a TAMO-style time-aligned multimodal
  profile per node, exposed in text/HTML reports and used as an additional
  candidate-root cue.
- **DiagnosticToolAgent:** exposes TAMO/FoA-style tool outputs before LLM
  diagnosis: root localization, fault classification, SOP matching and
  propagation/counterfactual support. These are advisory tool signals, not a
  verdict.
- **LLMHypothesisAgent:** when a real backend is configured, acts as the primary
  diagnostician. It receives only evidence IDs, topology edges and
  time-aligned/tool-audit profiles, then returns structured JSON hypotheses. A
  proposal is accepted into the blackboard only if the root exists and it cites
  real evidence.
- **Causal Analyst / Hypothesis Generator:** deterministic fallback/coverage
  agent. It fills gaps when the LLM fails or returns too few valid hypotheses;
  it no longer needs to be the main reasoning path.
- **Prosecutor / Defender / LLMStructuredCritic:** argue for/against each
  hypothesis using only grounded evidence. With a real backend, the structured
  critic adds falsification-oriented objections and missing-evidence notes via
  validated JSON; hallucinated hypothesis/evidence IDs are discarded.
- **LLMArbitrationAdvisor:** ranks the verified/criticized hypotheses before
  EWAC scoring. The advice is a bounded component (`LA`) in EWAC, not a verdict:
  GVL, uncertainty, margin and AgentChainAudit gates still decide acceptance.
- **AgentChainAudit / ConsensusRobustnessAudit:** summarize specialist votes
  and run a one-vote drop/flip stress test. This is the mABC-facing evidence
  that consensus is not a single opaque score.
- **LLMCounterfactualAudit:** stress-tests an accepted/leading verdict before
  remediation. It is tightening-only: valid checks may add rebuttals, increase
  uncertainty and create telemetry requests; they cannot approve or lower risk.
- **Verifier (GVL):** executes falsification checks; sets the verification gate V.
- **LLMEvidencePlanner / Evidence Acquisition Agent:** when a real backend is
  configured, the LLM proposes the next high-information telemetry requests
  from validated nodes/modalities; deterministic acquisition remains the
  fallback and adds upstream checks against symptom-as-cause.
- **Judge (EWAC-U):** computes `C(H)`, applies verification and uncertainty gates,
  and emits an accepted Verdict or a safe abstention.
- **AgentChainAudit:** records weighted votes from telemetry, dependency,
  fault-mapping, verifier, defender, historian and judge roles, giving the
  final EWAC decision an auditable multi-agent governance certificate.
- **Reliability-Calibrated Expert Arbiter:** selects which diagnostic expert/tool
  to trust for the current incident from calibration/history, e.g. Profile-EWAC
  versus a metric RCA expert on public traces, while preserving traceability and
  automation abstention when evidence is metric-only.
- **Knowledge/RAG (SOP + Ticket retrievers):** supply remediation SOPs and historical priors.
- **LLMRemediationPlannerAgent:** when a real backend is configured, chooses and
  composes the remediation plan from retrieved SOP candidates. Its JSON output
  is rejected if it invents a SOP id/action or omits rollback.
- **LLMProvisionalSOPDraftAgent:** when no validated SOP exists, drafts a
  Flow-of-Action/SOP-gap handoff procedure. Guardrails keep only evidence
  preservation, read-only checks, escalation and safety-hold steps; the plan is
  always non-executable until a human-approved SOP exists.
- **Action agents (Risk-Safety / LLM-routed ToolExecution / Validation):**
  assess per-step risk + rollback, gate on human approval (HITL), let a real LLM
  route approved steps to whitelisted sandbox tools when available, produce a
  sandboxed `ExecutionTrace`, then validate recovery.
- **ProcedureFlow agent:** compiles the selected SOP into a Flow-of-Action style
  executable contract; ungrounded SOP preconditions or pending HITL block validation.
  If no validated SOP exists, a safe `SOP-DRAFT-*` fallback creates read-only
  checks and escalation steps but blocks automated recovery claims.
- **Planner distillation exporter:** converts EDGAR/ProcedureFlow/ExecutionTrace traces into
  SFT/RFT JSONL records for a private SLM solution planner, with reward
  components for precondition grounding, rollback coverage, HITL compliance,
  execution safety and validation safety.
- **SOTA alignment auditor:** emits a runtime scorecard mapping the current
  blackboard artifacts to TAMO, mABC, MAS-SLM and Flow-of-Action, making
  SOTA-facing claims evidence-backed rather than only textual.
  `evaluate-sota-readiness` aggregates these cards across incidents and exports
  a JSON artifact with per-direction present/partial/missing rates plus a
  `sota_defense_card` mapping each claim to evidence, caveat and reproduce
  command.
  `evaluate-sota-ablation` adds a proxy ablation over mechanism families
  (multimodal perception, weighted consensus, workflow, SOP safety) to show
  where the combined method adds value.
- **LLM usage auditor:** records which LLM-first agents were active, which fell
  back to deterministic logic, and which guardrail protected each call site.
- **LLM communication agents:** render the adversarial debate and write a NOC
  operator brief after verdict/plan/execution. These agents are bounded: they
  cite blackboard evidence IDs and cannot bypass GVL, EWAC-U, HITL, ProcedureFlow,
  ExecutionTrace or Validation.

## 5. Collaboration & coordination mechanism

The Coordinator runs the **EDGAR** state machine. Perception fills the blackboard; the
reasoning agents conduct a structured **adversarial debate** (Prosecutor vs Defender) per
hypothesis; the Judge arbitrates via EWAC. Coordination is **blackboard-mediated** (shared
state, not point-to-point chatter), which keeps every claim traceable and bounds token cost.

## 6. End-to-end workflow

1. **E — Evidence:** perception agents normalize alarms/KPIs/logs/topology into typed evidence.
2. **D — Diagnosis:** LLMHypothesisAgent proposes evidence-grounded root/fault hypotheses; TACG/Causal Analyst fills fallback candidates only if needed.
3. **G — Grounded Arbitration:** debate; class-aware verification; EWAC-U arbitration.
   If inconclusive, request the most informative telemetry and repeat Evidence/Diagnosis.
4. **R — Remediation:** LLM/SOP Planner builds an SOP-grounded plan (risk +
   rollback), HITL gate optional, sandbox ToolExecution produces an
   `ExecutionTrace`, Validation confirms alarms cleared / KPIs restored, and a
   grounded operator brief is generated for NOC handoff.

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

## 9b. Role of the LLM

The LLM is now used as the **primary reasoning/planning engine when a real
backend is configured**, but it is not allowed to be the safety authority. In
offline mode, `MockLLM` keeps every run deterministic. With a real
OpenAI-compatible backend, including DeepSeek, the system makes 12 controlled
call sites:

| LLM call site | Purpose | Safety boundary |
|---|---|---|
| `LLMObservationFusionAgent` | Interpret fused alarm/KPI/log/topology profiles before diagnosis | validated node/evidence IDs; can only nudge observation roles/scores |
| `LLMHypothesisAgent` | Primary root/fault hypothesis generation | root must exist; ≥2 real evidence refs; still verified by GVL/EWAC |
| `LLMSelfConsistencyVote` | Aggregate multiple validated diagnosis samples (`--llm-samples`) | root/fault/evidence IDs validated; EWAC `LC` component only; cannot bypass gates |
| `LLMRemediationPlannerAgent` | Choose/compose SOP-grounded action plan | SOP id and action text must match retrieved SOPs; rollback required |
| `LLMProvisionalSOPDraftAgent` | Draft SOP-gap handoff plan when KB has no SOP | read-only/handoff only; always blocks automation |
| `LLMRiskReviewerAgent` | Review remediation risk after baseline HITL scoring | tightening-only: may increase risk, require HITL, or block; never approves |
| LLM tool router | Map approved SOP steps to sandbox executor tools | whitelist only; invalid tools/indices are discarded |
| `LLMStructuredCriticAgent` | Add structured arbitration critique before EWAC scoring | validated hypothesis/evidence IDs; can add rebuttals, cannot accept verdict |
| `LLMArbitrationAdvisorAgent` | Provide consensus-side ranking advice as EWAC component `LA` | validated hypothesis/evidence IDs; cannot bypass acceptance gates |
| `LLMCounterfactualAuditAgent` | Stress-test accepted/leading verdicts before remediation | tightening-only; can add rebuttals, uncertainty and telemetry requests, never approves |
| `LLMEvidencePlannerAgent` | Select next telemetry requests when diagnosis is inconclusive | validated node IDs and evidence kinds; observations only, no remediation |
| `DebateModerator` | Produce readable Prosecutor/Defender/Judge transcript | natural-language view of blackboard artifacts only |
| `ToolExecutionAgent` context | Supplies execution status/tool trace for handoff/distill | sandbox only; no external side effects in prototype |
| `LLMIncidentBriefAgent` | Produce NOC handoff brief after verdict/plan/execution/abstain | cited evidence refs are validated; cannot change verdict or plan |

For DeepSeek, the default backend is set to `deepseek-v4-pro` with thinking
enabled and `reasoning_effort=max`, while retaining the same evidence-or-abstain
guardrails. For higher-quality runs, `--llm-samples 3` or `5` enables bounded
self-consistency over diagnosis proposals.

## 10. Consensus / confidence / decision validation

EWAC produces a calibrated scalar `C(H)`; the **adversarial** Prosecutor/Defender structure and
the **verification gate** make acceptance contingent on grounding, not popularity. Validation
re-checks the network state after simulated remediation.

## 11. Prototype demo design

Runnable offline (deterministic MockLLM) or with a real OpenAI-compatible LLM. CLI: `list`,
`run` (`--debate --html --viz --require-approval`), `evaluate` (`--trials --noise`),
`evaluate-sota-readiness` (aggregate TAMO/mABC/MAS-SLM/Flow-of-Action artifact
coverage), `evaluate-sota-ablation` (proxy mechanism-family ablation),
`export-demo-bundle` (HTML/text report + SOTA JSON + planner distill manifest),
`export-planner-distill`; optional Streamlit UI embedding the TACG
SVG + debate transcript; HTML report; PNG TACG render.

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

Metrics: root-cause (Top-1) accuracy, fault-class accuracy, joint
root+fault correctness, selective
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

### Public RCAEval RE1/RE2/RE3 benchmark

The repository ships a JSONL benchmark contract and an RCAEval import path
(`telco_marco/benchmark.py`, `evaluate-dataset`, `import-rcaeval`,
`scripts/run_rcaeval_official.py`) with label isolation, dataset hashing,
Wilson intervals, paired bootstrap, and exact McNemar support. The current
artifact imports all nine RCAEval public datasets: 735 cases total, 267
calibration cases and 468 held-out test cases.

Official RCAEval BARO was reproduced case-aligned from commit `5e96b70` with
468/468 predictions and 0 failures. Official PC/CIRCA graph heads were
smoke-tested, but the full run hit FisherZ singular matrices and long-running
high-dimensional Train Ticket cases; those methods are therefore logged as
attempted, not used as reproduced SOTA. The main scored artifact is
`artifacts/rcaeval-official-baro-test-results.json`.

| Method | N | Root Acc | Fault Acc | Root+Fault Acc | Coverage | Unsafe auto |
|---|---:|---:|---:|---:|---:|---:|
| Official RCAEval BARO | 468 | 49.8% | 40.2% | 27.1% | 100.0% | 50.2% |
| Multi-source BARO proxy | 468 | 69.7% | 45.1% | 35.3% | 100.0% | 30.3% |
| PC-causal | 468 | 71.2% | 44.0% | 37.0% | 100.0% | 28.8% |
| RCD-or-PC proxy | 468 | 71.2% | 44.0% | 37.0% | 100.0% | 28.8% |
| TORAI proxy | 468 | 69.7% | 45.1% | 35.3% | 100.0% | 30.3% |
| **TELCO-MARCO** | 468 | 60.5% | 40.6% | 30.6% | 3.6% | 0.9% |

Compared with official BARO, TELCO-MARCO improves root accuracy by +10.7 pp
with paired bootstrap CI `[4.5, 16.7]` and exact McNemar p=7.27e-4. Fault
accuracy is essentially tied (+0.4 pp with CI crossing zero). Compared with
PC-causal, TELCO-MARCO is lower by 10.7 pp root accuracy. The defensible claim
is therefore selective safety: TELCO-MARCO accepts only 17/468 cases, has 76.5%
precision on accepted cases, and keeps unsafe automation to 0.9% of the full
test split.

## 14. Scientific contributions, limitations, future work

**Contributions:** (i) a topology + temporal causal graph (TACG) that constrains
candidate root hypotheses to causally reachable nodes; (ii) an evidence-weighted
adversarial consensus (EWAC-U) that produces a calibrated confidence and an
explicit verification/uncertainty acceptance gate; (iii) a grounded verification
layer plus active evidence acquisition that lets the system abstain and request
telemetry instead of guessing; (iv) a time-aligned multimodal observation
profile artifact that makes tool-assisted perception auditable; (v) a public
RCAEval RE1/RE2/RE3 adapter and case-aligned benchmark artifact with official
BARO plus stronger built-in baselines; (vi) AgentChainAudit and
ProcedureFlow/SOP-DRAFT artifacts that operationalize SOTA
ideas from mABC and Flow-of-Action without letting ungrounded LLM text control
execution; (vii) a planner SFT/RFT distillation path for MAS-SLM-style private
SLM training; (viii) a bounded LLM handoff layer that turns RCA/plan/validation
artifacts into an operator-facing incident brief without granting the LLM
decision authority; and (ix) an explicit incident-handling contract that maps
every accepted/abstained diagnosis to remediation, validation, HITL, or
telemetry-request artifacts.

**Limitations (stated plainly):**
- *Benchmark is signature-solvable.* The synthetic generator plants unique root
  signatures, so an `oracle_signature` baseline matches TELCO-MARCO's 100% on
  the clean/hard/missing-root tiers. The 100% figures show simulator
  consistency, not superiority over a strong baseline.
- *Published-baseline scope is still narrow.* RCAEval evidence now covers
  RE1/RE2/RE3 held-out cases and official BARO, but TAMO/FoA/mABC and official
  PC/CIRCA full graph heads still lack successful case-aligned prediction
  artifacts in this repo. Operator data is still absent.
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
