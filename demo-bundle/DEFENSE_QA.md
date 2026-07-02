# TELCO-MARCO Defense Q&A

## Pitch

TELCO-MARCO is a telecom diagnostic copilot: grounded RCA, active read-only telemetry acquisition, calibrated conclusive triage, and an operator handoff brief.

## What is the safety boundary?

The orchestrator exposes no network-change interface. Unknown IDs and malformed verifier/policy output fail closed. The NOC engineer is the final operational decision maker.

## How is consensus audited?

`AgentChainAudit` records weighted specialist votes and `ConsensusRobustnessAudit` checks single-vote drop/flip stability.

## Is EWAC-U optimal?

No. It is an interpretable monotone score. The conclusive threshold is selected on calibration data under a Clopper-Pearson error bound.

## What happens on inconclusive cases?

The system requests missing telemetry, retries within a query budget, then lists unavailable evidence and practical manual NOC checks.

## Evidence to open

- `incident_report.html`
- `SOTA_CLAIMS.md`
- `TELCO_MARCO_PAPER.tex`
