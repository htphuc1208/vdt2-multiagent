# TELCO-MARCO Defense Card

## Positioning

TELCO-MARCO is a telecom diagnostic copilot, not a network control agent. Its
novelty claim is the combination of grounded multi-agent RCA, active telemetry
acquisition, hybrid knowledge retrieval, calibrated selective triage, and a
human handoff artifact.

## Claim Ledger

| Claim | Runtime evidence | Caveat |
|---|---|---|
| Multimodal, topology-aware diagnosis | `TimeAlignedObservationProfile`, TACG, typed evidence | Depends on topology and telemetry quality |
| LLM-bounded verification | GVL structured output, direct-root evidence guard | LLM judgment can still be wrong; code only bounds it |
| Auditable multi-agent consensus | `AgentChainAudit`, `ConsensusRobustnessAudit`, EWAC components | Not a proof of causal truth |
| Active missing-data recovery | `InformationRequest`, provider fulfillment status, repeated diagnosis | Provider is read-only and budget-limited |
| Calibrated conclusive triage | policy threshold, CP upper bound, calibration/test split | Bound is distribution-dependent |
| Grounded SOP/ticket RAG | retrieval audit, approved/effective filters, redaction | Retrieval quality depends on corpus |
| Human-operable fallback | `inconclusive` brief with missing data and manual checks | Requires NOC follow-through |
| Real-incident provenance | Rogers 2022 public artifact with CRTC/Rogers sources | Retrospective, not private replay |

## Safety Boundary

- No network-change API exists in the orchestrator.
- Telemetry acquisition is read-only.
- Unknown evidence, node, and SOP IDs are rejected.
- Malformed GVL or policy output fails closed.
- Multi-root cases require explicit decomposition.
- The final operational consumer is a human NOC engineer.

## EWAC-U Answer

EWAC-U is an interpretable scoring family, not an optimal formula. The score is
used for ranking and decomposition. A separate policy chooses the conclusive
threshold using constrained calibration and a one-sided Clopper-Pearson
accepted-error upper bound.

## Coverage Answer

Report conclusive-triage coverage and its error/precision together. Do not
promise a fixed 20% result in advance. A 20%+ operating point is acceptable
only when calibration establishes the risk bound and held-out evaluation
confirms transfer. Inconclusive cases remain useful through active telemetry
requests and explicit manual investigation guidance.

## Evidence Hierarchy

1. Held-out benchmark artifact with frozen policy.
2. Risk-coverage and confidence-calibration artifacts.
3. Runtime blackboard/report trace.
4. Rogers public real-incident retrospective.
5. Synthetic mechanism and noise tests.

## Honest Limitations

- no operator-private replay yet;
- no prospective engineer productivity study;
- public metric traces omit important NOC modalities;
- calibration can degrade under distribution shift;
- real telemetry connectors need operator security review.
