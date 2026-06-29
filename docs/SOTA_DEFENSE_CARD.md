# TELCO-MARCO — SOTA defense card

Tài liệu 1–2 trang để dùng khi viết slide hoặc trả lời phản biện. Mục tiêu là
giải thích phương pháp **đủ mạnh để tiệm cận các hướng SOTA**, nhưng vẫn dễ hiểu:

> **TELCO-MARCO không để LLM tự phán quyết. LLM đề xuất; agent kiểm chứng; SOP
> khóa hành động; audit chứng minh quyết định.**

---

## 1. Luận điểm 30 giây

Trong xử lý sự cố mạng viễn thông, kết quả đúng không chỉ là “root cause label”.
Một hệ thống hữu ích cho NOC phải trả lời được:

1. root cause là gì;
2. bằng chứng nào ủng hộ;
3. còn thiếu telemetry nào;
4. có được phép hành động không;
5. rollback/validation ra sao;
6. ai/chốt nào chịu trách nhiệm nếu automation bị chặn.

TELCO-MARCO giải bài toán này bằng vòng lặp **EDGAR**:

```text
Evidence → Diagnosis → Grounded Arbitration → Remediation
```

Điểm mới là **selective safety**: đủ bằng chứng thì accept và lập kế hoạch xử
lý; thiếu bằng chứng thì abstain, ghi uncertainty và hỏi thêm telemetry.

---

## 2. Phương pháp trong 4 lớp

| Lớp | Câu nói dễ bảo vệ | Artifact trong hệ thống |
|---|---|---|
| 1. Tools observe | Không nhét raw telemetry thẳng vào LLM; trước hết chuẩn hóa alarm/KPI/log/topology thành evidence có ID. | `TimeAlignedObservationProfile`, `DiagnosticToolAudit`, `TACG` |
| 2. LLM proposes | Dùng LLM mạnh ở nơi LLM giỏi: diễn giải profile, sinh hypothesis, phản biện, chọn telemetry, lập SOP plan. | `LLMHypothesisAgent`, `LLMSelfConsistencyVote`, `LLMStructuredCriticAgent`, `LLMRemediationPlannerAgent` |
| 3. Agents verify | LLM không được tự chốt. Verdict phải qua topology, fault signature, rebuttal, uncertainty và consensus margin. | `GVL`, `EWAC-U`, `AgentChainAudit`, `ConsensusRobustnessAudit` |
| 4. SOP gates action | Accept RCA chưa đủ để hành động; plan phải có precondition, rollback, HITL, execution trace và validation. | `ProcedureFlow`, `ExecutionTrace`, `Validation`, `LLMRiskReviewerAgent` |

Một câu chốt:

> **TAMO giúp quan sát, mABC giúp đồng thuận, MAS-SLM giúp workflow telco,
> Flow-of-Action giúp khóa SOP; TELCO-MARCO ghép bốn hướng này thành một
> incident-handling contract có evidence-or-abstain.**

---

## 3. So sánh nhanh với TAMO, mABC, MAS-SLM, Flow-of-Action

| Hướng SOTA | Họ mạnh ở đâu? | TELCO-MARCO học gì? | TELCO-MARCO thêm gì để dễ bảo vệ? |
|---|---|---|---|
| TAMO | Tool-assisted multimodal RCA. | Observation profile + diagnostic tools + LLM observation fusion. | Tool chỉ advisory; verdict vẫn qua GVL/EWAC, nên không bị tool/LLM tự quyết. |
| mABC | Multi-agent workflow và weighted voting. | Prosecutor/Defender/Verifier/Judge + AgentChainAudit. | Vote có evidence refs và stress test drop/flip một vote, tránh “nhiều agent nói hay nên đúng”. |
| MAS-SLM | Telecom troubleshooting workflow, planner/executor/HITL, SLM tuning. | EDGAR NOC flow, LLM SOP planner, HITL, execution trace, planner distill JSONL. | Không yêu cầu fine-tune ngay; prototype chạy offline/LLM API và có đường distill sau. |
| Flow-of-Action | SOP-constrained RCA/action để giảm ReAct drift. | ProcedureFlow, SOP preconditions, rollback, validation gates. | SOP-DRAFT cho long-tail fault chỉ read-only/handoff, không tự claim recovery. |

---

## 4. Công thức quyết định nên trình bày

Chỉ cần nói công thức ở mức ý tưởng, không cần biến thành toán quá nặng:

```text
Confidence = evidence + multimodal support + topology consistency
           + temporal order + prior + counterfactual support
           + bounded LLM advice
           - rebuttal - verification failure - uncertainty
```

Điều kiện accept:

```text
Accept ⇔ verified
      ∧ uncertainty thấp
      ∧ top hypothesis thắng đủ margin
      ∧ confidence đủ cao
      ∧ agent-chain audit pass
      ∧ SOP/ProcedureFlow/HITL/Validation hợp lệ
```

Cách trả lời nếu bị hỏi “vì sao phức tạp?”:

> Phức tạp nằm ở môi trường telco, không nằm ở công thức. Em giữ phương pháp
> thành bốn gate dễ hiểu: có evidence, hợp topology, qua phản biện, và an toàn
> theo SOP. Mỗi gate tương ứng một rủi ro vận hành thật.

---

## 5. Claim được nói và claim không nên nói

### Nên nói

- Hệ thống là **multi-agent AI copilot hỗ trợ xử lý sự cố mạng viễn thông**,
  không chỉ là classifier root cause.
- Cách tiếp cận là **LLM-first but guardrail-bounded**: tận dụng LLM mạnh nhưng
  không trao quyền quyết định an toàn cuối cùng cho LLM.
- Điểm mạnh định lượng chính là **selective safety**:
  - EWAC-U gated: 0% unsafe acceptance trên mixed-safety run;
  - score-only có unsafe acceptance 13.3%;
  - bỏ verification + uncertainty gate gây 30% wrong-accept ở missing-root-evidence;
  - active acquisition phục hồi 100% khi telemetry gốc đến muộn;
  - concurrent-fault safe escalation 20/20.
- Public benchmark claim có phạm vi:
  - RCAEval RE1/RE2/RE3 held-out 468 case;
  - TELCO-MARCO đạt 60.5% root / 40.6% fault / 30.6% root+fault;
  - official RCAEval BARO đạt 49.8% root, PC-causal proxy đạt 71.2% root;
  - claim chính là selective safety: 3.6% coverage, 0.9% unsafe auto.

### Không nên nói

- Không nói “đã vượt toàn bộ SOTA”.
- Không dùng 100% simulator accuracy làm claim chính, vì oracle-signature cũng
  đạt 100%.
- Không nói hệ thống đã sẵn sàng điều khiển mạng thật; executor hiện là sandbox.
- Không nói LLM đảm bảo đúng; LLM chỉ sinh proposal, còn hệ thống kiểm chứng.

---

## 6. 6 câu hỏi phản biện khó và câu trả lời ngắn

**Q1. Vì sao không dùng một LLM lớn duy nhất?**  
Vì single-agent trộn quan sát, suy luận, phản biện và hành động trong một
context nên dễ hallucinate. TELCO-MARCO dùng LLM để đề xuất, nhưng verdict phải
qua evidence ID, TACG, GVL, EWAC-U, ProcedureFlow, HITL và Validation.

**Q2. Multi-agent ở đây có phải chỉ là vote?**  
Không. Flat vote là baseline yếu. Agent trong TELCO-MARCO có vai trò khác nhau:
người tìm bằng chứng, người phản biện, người kiểm chứng, judge, risk reviewer,
planner. Vote nếu có thì là weighted evidence vote và có robustness audit.

**Q3. Nếu simulator 100% thì có bị overfit không?**  
Có thể, nên em không dùng nó làm claim chính. Em đưa oracle-signature vào để
chứng minh mình không cherry-pick. Claim chính là safety khi thiếu/nhiễu
evidence và kết quả RCAEval RE1/RE2/RE3 có split/artifact case-aligned.

**Q4. LLM có thể bịa evidence ID/SOP ID thì sao?**  
Output LLM bị validate bằng schema và blackboard. Evidence ID, node ID, SOP ID,
action, rollback và tool index không tồn tại thì bị loại hoặc fallback.

**Q5. Khi thiếu evidence gốc thì hệ thống làm gì?**  
Nếu còn log/KPI đủ signature thì vẫn có thể accept. Nếu thiếu cả alarm/log gốc,
hệ thống abstain, tăng uncertainty và sinh `InformationRequest`. Khi telemetry
đến muộn, EDGAR chạy lại diagnosis.

**Q6. So với SOTA, điểm khác biệt một câu là gì?**  
TELCO-MARCO không chọn một hướng duy nhất; nó ghép tool-assisted perception
(TAMO), weighted multi-agent consensus (mABC), telecom workflow/planner
(MAS-SLM), SOP constraint (Flow-of-Action) thành một contract vận hành:
**accept thì có SOP/rollback/validation, không chắc thì abstain và hỏi thêm dữ
liệu**.

---

## 7. Lệnh tái lập nên đưa vào slide/phụ lục

```bash
# End-to-end incident + debate + report artifacts
TELCO_MARCO_LLM=mock python3 -m telco_marco.cli run --scenario 8 --debate

# Selective safety: EWAC-U gated vs score-only
TELCO_MARCO_LLM=mock python3 -m telco_marco.cli evaluate-risk --trials 45 --seed 7

# Active acquisition: missing root evidence → ask telemetry → re-diagnose
TELCO_MARCO_LLM=mock python3 -m telco_marco.cli evaluate-active --trials 15 --seed 7

# Concurrent faults: escalate instead of unsafe single-root automation
TELCO_MARCO_LLM=mock python3 -m telco_marco.cli evaluate-concurrent --trials 20 --seed 7

# SOTA artifact coverage
TELCO_MARCO_LLM=mock python3 -m telco_marco.cli evaluate-sota-readiness --trials 9 --seed 7

# Demo bundle for submission/defense
TELCO_MARCO_LLM=mock python3 -m telco_marco.cli export-demo-bundle \
  --output-dir /tmp/telco-marco-bundle --scenario 8 --seed 42
```

---

## 8. Một slide kết luận gợi ý

```text
TELCO-MARCO = LLM-first incident-handling copilot for telecom

1. Evidence-grounded: mọi claim có evidence ID.
2. Topology-aware: tránh nhầm downstream symptom thành root.
3. Adversarial consensus: prosecutor/defender/verifier/judge.
4. Selective safety: thiếu bằng chứng thì abstain + hỏi telemetry.
5. SOP-constrained action: rollback, HITL, execution trace, validation.
6. SOTA-aligned: TAMO + mABC + MAS-SLM + Flow-of-Action, nhưng claim trung thực.
```
