# TELCO-MARCO Method Card

Một trang để giải thích đề tài trước khi đi vào chi tiết.

## Mục tiêu

Xây dựng một hệ thống multi-agent AI hỗ trợ xử lý sự cố mạng viễn thông: không chỉ đoán root cause, mà còn biết thiếu dữ liệu gì, có nên hành động không, hành động theo SOP nào, rollback ra sao và kiểm chứng phục hồi thế nào.

## Phương pháp trong 1 câu

**Tools observe → Agents debate → SOP gates action → Audits prove.** Tất cả đi qua Blackboard nên mọi kết luận đều truy vết được bằng evidence ID.

## 4 lớp dễ nhớ

| Lớp | Làm gì? | Artifact nên mở |
|---|---|---|
| 1. Tools observe | Gom alarm/KPI/log/topology, tạo tool signal cho root/fault/SOP | `TimeAlignedObservationProfile`, `DiagnosticToolAudit` |
| 2. Agents debate | LLM/tool đề xuất, critic phản biện, verifier kiểm chứng, EWAC chấm điểm | `Hypothesis`, `Argument`, `Verdict` |
| 3. SOP gates action | Chỉ hành động khi có SOP flow, rollback, HITL và sandbox trace | `ProcedureFlow`, `ExecutionTrace` |
| 4. Audits prove | Ghi lại LLM usage, SOTA alignment, consensus robustness và claim ledger | `LLMUsageAudit`, `SOTAAlignmentCard`, `ConsensusRobustnessAudit` |

## Tiệm cận SOTA theo cách đơn giản

| Hướng SOTA | TELCO-MARCO dùng gì? | Coverage trong bundle |
|---|---|---:|
| TAMO | multimodal profile + diagnostic tools + TACG | 100.0% |
| mABC | weighted specialist votes + drop/flip one-vote stress test | 100.0% |
| MAS-SLM | telecom workflow + planner/executor/HITL + distill JSONL | 100.0% |
| Flow-of-Action | SOP-constrained action flow + rollback/validation gate | 100.0% |

## Bằng chứng nhanh

- Scenario demo: `8` · seed `42`.
- Readiness score: `1.000`.
- Unsafe acceptance: `0.0%`.
- Observation profile coverage: `100.0%`.
- Diagnostic tool audit coverage: `100.0%`.
- Consensus robustness coverage: `100.0%`.
- Procedure flow coverage: `100.0%`.
- Execution trace coverage: `100.0%`.

## Cách nói khi bị hỏi 'có quá phức tạp không?'

Không. Phức tạp nằm trong guardrail; câu chuyện vận hành chỉ có 4 bước: **quan sát bằng tool, tranh luận bằng agent, khóa hành động bằng SOP, chứng minh bằng audit**.

## File nên mở tiếp

1. `incident_report.html` — trace một incident.
2. `DEFENSE_QA.md` — câu trả lời phản biện.
3. `SOTA_CLAIMS.md` — claim/evidence/caveat.
4. `TELCO_MARCO_PAPER.tex` — bản paper LaTeX 2 cột.
5. `SOTA_DEFENSE_CARD.md` — cheat sheet SOTA/phản biện.
