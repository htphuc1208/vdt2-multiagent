# TELCO-MARCO Defense Q&A

Generated from the demo bundle artifacts. Keep answers short; point to the artifact if the committee asks for proof.

## 20-second pitch

TELCO-MARCO is a multi-agent AI copilot for telecom incident handling. It does four simple things: collect typed evidence, diagnose with LLM/tool assistance, arbitrate with grounded multi-agent checks, then execute only SOP-constrained remediation with rollback, HITL and validation.

## One-line method

`Evidence → Diagnosis → Grounded Arbitration → Remediation`, all through a blackboard so every claim has an evidence ID.

## If asked: is this too complex?

No. The implementation has many guardrails, but the defense story has only four layers: **tools observe**, **agents debate**, **SOP gates action**, **audits prove what happened**.

## Q1. What is new compared with a normal RCA classifier?

A classifier stops at root prediction. TELCO-MARCO produces an operator workflow: root/fault hypothesis, uncertainty, missing telemetry requests, SOP plan, rollback, HITL state, sandbox execution trace and validation result.

Evidence to cite:

- Report: `incident_report.html`
- SOTA claims: `SOTA_CLAIMS.md`
- Reproduce: `python3 -m telco_marco.cli run --scenario 8 --seed 42 --html incident_report.html`

## Q2. How is it aligned with TAMO?

TAMO-style strength is tool-assisted multimodal RCA. This project keeps that idea simple: `TimeAlignedObservationProfile` fuses alarm/KPI/log timing, and `DiagnosticToolAudit` exposes root-localization, fault-class, SOP-match and propagation tool signals to the LLM.

- TAMO present rate: `100.0%`
- Observation profile coverage: `100.0%`
- Diagnostic tool audit coverage: `100.0%`

## Q3. How is it aligned with mABC?

mABC-style strength is multi-agent weighted consensus. TELCO-MARCO has `AgentChainAudit` specialist votes and a `ConsensusRobustnessAudit`: drop/flip one specialist vote and check whether support still clears the threshold.

- mABC present rate: `100.0%`
- Agent-chain audit coverage: `100.0%`
- Consensus robustness audit coverage: `100.0%`

## Q4. How is it aligned with MAS-SLM?

MAS-SLM-style strength is a telecom troubleshooting workflow, not just RCA. TELCO-MARCO has LLM/SOP planning, risk/HITL review, sandbox execution, validation and `planner_distill.jsonl` for future SFT/RFT of a private solution planner.

- MAS-SLM present rate: `100.0%`
- Procedure flow coverage: `100.0%`
- Execution trace coverage: `100.0%`
- Distill file: `planner_distill.jsonl`

## Q5. How is it aligned with Flow-of-Action?

Flow-of-Action-style strength is SOP-constrained reasoning/action. TELCO-MARCO requires a `ProcedureFlow` with grounded preconditions, rollback, HITL approval state and validation before claiming recovery.

- Flow-of-Action present rate: `100.0%`
- Unsafe acceptance rate: `0.0%`

## Q6. How do you prevent LLM hallucination?

LLM output is useful but never authoritative. Hypotheses must cite real evidence IDs; invalid nodes/SOPs/tools are rejected; EWAC/GVL and uncertainty gates decide; high-risk actions need HITL; validation is based on observable recovery, not ground truth.

- LLM active/fallback avg: `1.0` / `9.0`
- LLM usage audit coverage: `100.0%`

## Q7. What is the strongest result to mention?

- Mean SOTA-readiness score: `1.000`
- Root accuracy in this readiness run: `100.0%`
- Fault-class accuracy in this readiness run: `100.0%`
- Full-method proxy E2E workflow success: `66.7%`

## Q8. What should you admit as limitation?

Do not claim universal SOTA. The honest claim is: SOTA-aligned architecture plus reproducible synthetic/public-adapter evidence. Real operator replay, larger public suites and live OSS/NMS integration are future validation steps.

## Q9. What command should reproduce the defense bundle?

```bash
python3 -m telco_marco.cli export-demo-bundle --output-dir /tmp/telco-marco-bundle --scenario 8 --seed 42 --llm-provider mock
```

## Q10. Which files should the committee open?

1. `index.html` — landing page.
2. `incident_report.html` — one incident trace.
3. `SOTA_CLAIMS.md` — claim/evidence/caveat ledger.
4. `sota_readiness.json` — machine-readable readiness.
5. `sota_ablation.json` — proxy ablation.
