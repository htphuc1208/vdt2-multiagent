# Phát triển hệ thống đa tác tử hỗ trợ xử lý sự cố mạng viễn thông

*Phạm Hữu Chiến Thắng, [Họ tên mentor]¹*  
¹ *[Đơn vị mentor hướng dẫn] – [email mentor hướng dẫn]*

---

## 1. GIỚI THIỆU CHUNG

Trong vận hành mạng viễn thông 4G/5G, một sự cố hiếm khi xuất hiện dưới dạng một
cảnh báo đơn lẻ. Kỹ sư phải đọc đồng thời alarm, KPI, log, topology, SOP và lịch
sử ticket. Khi có cascading fault hoặc alarm storm, số triệu chứng downstream có
thể nhiều hơn nguyên nhân gốc, làm các cách tiếp cận “node nào nhiều alarm nhất”
hoặc single-agent LLM dễ chẩn đoán sai và sinh khuyến nghị thiếu an toàn.

Đề tài xây dựng prototype **TELCO-MARCO** (*Telecom Multi-Agent Reasoning &
Consensus Orchestration*) như một **AI copilot cho NOC/telco operation**: nhận
telemetry, truy vết nguyên nhân gốc, đề xuất kế hoạch xử lý và **kiểm soát rủi ro
trước khi tự động hóa**. Mục tiêu:

1. xác định root cause có truy vết evidence;
2. giảm hallucination bằng phản biện, kiểm chứng chữ ký lỗi và uncertainty gate;
3. nếu thiếu dữ liệu thì **abstain** và sinh yêu cầu telemetry thay vì đoán bừa.

Luận điểm trung tâm của đề tài **không phải** “đạt accuracy cao hơn mọi phương
pháp”, mà là **selective safety**: đủ bằng chứng thì accept và đề xuất xử lý;
thiếu bằng chứng thì từ chối tự động hóa, nêu rõ độ bất định và yêu cầu thêm dữ
liệu. Đây là tính chất quan trọng nhất cho một copilot vận hành thật.

Sinh viên trực tiếp khảo sát phương pháp RCA bằng LLM/multi-agent, thiết kế kiến
trúc EDGAR, cài đặt package Python khoảng **16.441 dòng**, viết **2.879 dòng test**
(tổng **97 hàm test** trên 5 test file), xây dựng simulator
telco, các benchmark an toàn, adapter dữ liệu, CLI/demo, HTML report và tài liệu
bảo vệ.

---

## 2. NỘI DUNG VÀ PHƯƠNG PHÁP

### 2.1. Kiến trúc hệ thống

TELCO-MARCO tuân theo vòng lặp **EDGAR**: Evidence → Diagnosis → Grounded
Arbitration → Remediation. Điểm neo thiết kế là **xử lý sự cố end-to-end**:
RCA không đứng một mình, mà phải sinh ra quyết định vận hành an toàn, kế hoạch
khắc phục, kiểm chứng sau xử lý và brief bàn giao cho NOC.

```text
Orchestration: Coordinator / EDGAR state machine
Perception:    Alarm · KPI · Log · Topology agents       → typed Evidence
Reasoning:     DiagnosticToolAgent · LLMHypothesisAgent primary
               Causal/Hypothesis fallback
               Prosecutor · Defender · LLMStructuredCritic
               LLMArbitrationAdvisor · LLMCounterfactualAudit · Verifier (GVL)
               LLMEvidencePlanner · Evidence Acquisition fallback → telemetry requests
Consensus:     Judge (EWAC-U) · Reliability Arbiter       → Verdict / Abstain
Knowledge:     SOP Retriever · Ticket-History Retriever
Action:        LLM/SOP Planner · ProcedureFlow · Risk/Safety (HITL)
               sandbox ToolExecution · Validation
LLM Layer:     Primary diagnosis · SOP planning · Debate renderer · NOC brief
Blackboard:    TACG + Evidence + Hypothesis + debate transcript + execution trace
```

Các tác tử không chat tự do mà đọc/ghi qua **Blackboard**, nên mọi kết luận đều
trả lời được: ai tạo ra, dựa trên evidence nào, ở vòng lặp nào. Khi bật API,
LLM được dùng như **bộ não chẩn đoán/lập kế hoạch chính**: sinh hypothesis bằng
JSON có evidence refs, có thể chạy self-consistency nhiều mẫu với
`--llm-samples`, và chọn/combine SOP plan. Tuy nhiên LLM không thay Judge,
Verifier hay safety gate; output phải trích evidence/SOP ID thật, qua GVL/EWAC,
ProcedureFlow, HITL và sandbox `ExecutionTrace` trước khi Validation được phép
báo phục hồi.

Để bám đúng mục tiêu **hỗ trợ xử lý sự cố mạng viễn thông**, mỗi pha EDGAR được
thiết kế tương ứng một bước trong workflow NOC:

| Bước xử lý sự cố | Agent/chức năng chính | Đầu ra vận hành |
|---|---|---|
| Thu thập tín hiệu | Alarm/KPI/Log/Topology agents | Evidence có ID, timestamp, node, modality |
| Khoanh vùng nguyên nhân | LLMHypothesisAgent + TACG fallback | Danh sách root-cause hypothesis có causal path |
| Kiểm chứng trước khi hành động | Prosecutor/Defender/Verifier + EWAC-U | Verdict accept/abstain kèm confidence, uncertainty, lý do |
| Thiếu dữ liệu | LLMEvidencePlanner + Evidence Acquisition fallback | `InformationRequest` hỏi đúng telemetry cần bổ sung |
| Khắc phục an toàn | LLM/SOP Planner + ProcedureFlow + Risk/HITL + ToolExecution + Validation | Action plan, rollback, approval state, execution trace, kết quả xác thực |
| Bàn giao ca trực | LLMIncidentBriefAgent | Brief NOC: trạng thái, root cause, evidence refs, next steps, HITL |

### 2.2. Điểm mới của phương pháp

- **TACG — Topology-Aware Causal Graph:** biểu diễn quan hệ upstream/downstream,
  coverage, specificity và temporal precedence để tránh nhầm triệu chứng
  downstream thành nguyên nhân gốc.
- **EWAC-U — Evidence-Weighted Adversarial Consensus with Uncertainty:** Judge
  chấm hypothesis bằng evidence strength (E), corroboration đa modality (S),
  causal consistency (G), prior ticket (P), temporal order (T), counterfactual
  propagation (K), rebuttal (R), verification gate (V) và uncertainty (U).
- **GVL + Active Evidence Acquisition:** hypothesis chỉ được accept nếu khớp
  fault signature và đủ bằng chứng; khi thiếu evidence, hệ thống sinh
  `InformationRequest` (xếp theo expected information gain) và **tái chẩn đoán**
  khi dữ liệu mới đến.
- **LLM active evidence planning:** với backend thật, `LLMEvidencePlannerAgent`
  chọn node/modality cần query tiếp theo từ danh sách node hợp lệ; request sai
  node/kind bị loại, deterministic acquisition chỉ còn là fallback.
- **TimeAlignedObservationProfile:** fusion agent gom alarm/KPI/log theo node,
  chuẩn hóa onset thời gian, modality coverage, metric-family strength và
  downstream support; đây là “perception tool” nhẹ để cạnh tranh hướng TAMO.
- **DiagnosticToolAudit:** toolbench trước LLM gồm root localization,
  fault-classification, SOP matching và propagation/counterfactual support; LLM
  nhận tool outputs này trong context nhưng Judge/GVL vẫn quyết định.
- **Reliability-Calibrated Expert Arbiter:** học từ calibration/history xem RCA
  expert nào đáng tin theo source, predicted root và confidence bucket; dùng
  Wilson lower bound để tránh overfit bucket nhỏ, rồi đóng băng policy trên
  held-out test.
- **Calibration-only Shortlist Reranker:** với metric-only public trace, root
  đúng thường nằm trong top-k nhưng không phải top-1; reranker học trên
  calibration split độ tin cậy của ứng viên theo source/root/fault/rank, chọn
  lại root trong shortlist mà không dùng nhãn test.
- **Calibration-only Fault-Class Corrector:** sau khi chọn root, hệ thống học
  từ calibration các pattern `source/root/fault/method` thường bị nhầm sang fault
  class nào; chỉ sửa nhãn fault khi bucket đủ support, không đổi root và không
  bật automation.
- **AgentChainAudit + ProcedureFlow:** mỗi verdict có audit weighted-vote kiểu
  mABC nhưng dựa trên evidence/EWAC, và mỗi plan phải compile thành SOP flow có
  precondition, rollback, HITL và validation gate giống tinh thần
  Flow-of-Action/MAS-SLM.
- **LLM-first observation/diagnosis/arbitration/planning/safety:** với backend thật,
  `LLMObservationFusionAgent` diễn giải profile đa nguồn,
  `LLMHypothesisAgent` là đường chẩn đoán chính, `LLMStructuredCriticAgent`
  thêm phản biện có cấu trúc, `LLMArbitrationAdvisorAgent` đưa ranking advice
  làm thành phần EWAC `LA`, `LLMCounterfactualAuditAgent` stress-test verdict
  đã accept và chỉ được tăng uncertainty/thêm rebuttal/yêu cầu telemetry, còn
  `LLMRemediationPlannerAgent` là đường lập kế hoạch SOP chính;
  `LLMRiskReviewerAgent` chỉ được tăng risk/bắt HITL/block.
  Rule-based chỉ còn là adapter, fallback hoặc guardrail. LLM tạo phương án,
  còn hệ thống kiểm chứng và khóa an toàn.
- **Sandbox ExecutionTrace:** sau ProcedureFlow, `ToolExecutionAgent` sinh trace
  từng bước `executed/blocked/skipped` và tool giả lập (`read_observability`,
  `simulated_remediation`, `handoff_ticket`). Khi có backend thật, LLM tool
  router chọn tool từ whitelist cho từng SOP step; tool/index lạ bị loại.
  Validation chỉ được báo success khi có execution certificate hợp lệ.
- **Safe SOP-DRAFT fallback:** nếu không có SOP khớp long-tail fault, hệ thống
  dùng `LLMProvisionalSOPDraftAgent` để sinh thủ tục tạm thời chỉ gồm
  read-only checks + handoff/escalation + safety hold; mọi bước corrective bị
  loại và validation recovery bị chặn cho tới khi có SOP/human approval.
- **Planner SLM distillation:** CLI `export-planner-distill` sinh JSONL SFT/RFT
  từ EDGAR trace + SOP + ProcedureFlow + ExecutionTrace, gồm prompt không chứa
  ground truth, completion kế hoạch xử lý và reward grounding/safety để huấn
  luyện SLM nội bộ.
- **SOTA alignment card:** mỗi run sinh scorecard runtime map artifact hiện có
  sang TAMO, mABC, MAS-SLM và Flow-of-Action; nhờ vậy claim SOTA-facing có bằng
  chứng trực tiếp trong report.
- **SOTA-readiness aggregate:** CLI `evaluate-sota-readiness` chạy nhiều
  incident và tổng hợp present/partial/missing rate cho từng hướng SOTA cùng
  coverage của artifact (`LLMUsageAudit`, `SOTAAlignmentCard`, `ExecutionTrace`,
  `ProcedureFlow`), tạo JSON có thể đính kèm báo cáo. JSON này kèm
  `sota_defense_card`: mỗi claim có evidence, caveat và lệnh tái lập.
- **SOTA-family proxy ablation:** CLI `evaluate-sota-ablation` so sánh full
  TELCO-MARCO với các proxy thiếu cơ chế TAMO/mABC/MAS-SLM/Flow-of-Action để
  chứng minh giá trị của tổ hợp perception–consensus–workflow–SOP safety.
- **Demo bundle:** CLI `export-demo-bundle` đóng gói `index.html` landing page,
  report HTML/text, `sota_readiness.json`, `sota_ablation.json`,
  `SOTA_CLAIMS.md`, `METHOD_CARD.md`, `DEFENSE_QA.md`, planner distill JSONL
  và manifest tái lập vào một thư mục để nộp/bảo vệ.
- **LLM usage audit:** mỗi run tóm tắt agent LLM nào active/fallback và guardrail
  nào bảo vệ output; chứng minh hệ thống khai thác LLM mạnh nhưng có kiểm soát.
- **Incident-handling contract:** mọi verdict phải có “đầu ra vận hành” đi kèm:
  accept thì có action plan + rollback + validation; abstain thì có uncertainty
  và `InformationRequest`; metric-only thì chỉ hỗ trợ chẩn đoán, không tự động
  khắc phục nếu thiếu alarm/log hoặc HITL.

```text
C(H) = w₁E + w₂S + w₃G + w₄P + w₅T + w₆K − w₇R − w₈(1−V) − w₉U
Accept ⇔ verified ∧ U ≤ Umax ∧ margin ≥ δ ∧ confidence ≥ τ
```

Với dữ liệu metric-only (không alarm/log), hệ thống dùng nhánh **Profile-EWAC**:
tính robust pre/post distribution shift cho mỗi metric (`anomaly_score`,
`persistence`, `metric_family`), xếp hạng root nhưng **abstain automation** vì
chưa có bằng chứng độc lập.

### 2.3. Công nghệ và quy trình

- Python 3.13; backend offline `MockLLM` (mặc định, tất định), tùy chọn
  OpenAI/DeepSeek API qua biến môi trường. Khi chọn DeepSeek, cấu hình mặc định
  dùng `deepseek-v4-pro` với thinking enabled và `reasoning_effort=max`.
- LLM được dùng ở 12 điểm có kiểm soát: observation-profile interpretation,
  primary hypothesis generation, self-consistency diagnosis sampling,
  structured arbitration critique, arbitration ranking advice, active evidence
  planning, SOP-grounded remediation planning, SOP-gap drafting,
  tightening-only risk review, sandbox tool routing, grounded debate transcript
  và execution-aware operator brief/planner distillation.
- NetworkX cho TACG; CLI, Streamlit, HTML report, PNG visualization.
- Adapter FM/PM/CMDB JSON; `BufferedTelemetryProvider` mô phỏng dữ liệu đến muộn.
- Protocol benchmark JSONL: xóa ground truth trước inference, ghi SHA-256 dataset.

---

## 3. KẾT QUẢ THỰC HIỆN

| Thành phần | Kết quả |
|---|---|
| Hệ thống agent | Orchestrator, Blackboard, TimeAlignedObservationProfile, DiagnosticToolAudit, LLM observation fusion, TACG, EWAC-U, GVL, AgentChainAudit, ConsensusRobustnessAudit, LLM counterfactual audit, debate, LLM/SOP planner, LLM risk review, ProcedureFlow, ToolExecution, validation, evidence acquisition, LLM usage audit, SOTA alignment card |
| Simulator telco | 9 fault classes (transport, cell, core NF, PRB, fibre, power, config, NG signalling, DNS) |
| Noise model | 8 mô hình + hard composite (dropped alarm, duplicate storm, clock skew, …) |
| Safety | Abstain khi thiếu bằng chứng, HITL per-step, rollback, validation không đọc ground truth |
| Benchmark | risk-coverage, statistical risk-bound, active acquisition, concurrent-fault, SOTA-readiness aggregate, SOTA-family proxy ablation, JSONL protocol, planner SFT/RFT export |
| Public RCAEval | RE1/RE2/RE3 adapter, 735 case import, official BARO bridge, baseline comparison artifact |
| LLM hỗ trợ vận hành | Diagnostic tool outputs in LLM context, LLM observation interpretation, LLM-first hypothesis generation, bounded self-consistency vote, structured critique, arbitration advice, counterfactual verdict stress-test, active evidence planning, SOP planning/SOP-gap drafting, tightening-only risk review, tool routing, grounded debate transcript, execution-aware NOC operator brief |
| Demo | CLI `run / evaluate / evaluate-active / evaluate-risk / evaluate-concurrent / evaluate-sota-readiness / evaluate-sota-ablation / export-demo-bundle`, HTML report, TACG viz |
| Kiểm thử | Unit/integration tests cho agent, RCAEval import, benchmark, CLI và LLM metering |

Ví dụ end-to-end (sự cố DNS):

```text
VERDICT: ACCEPT CORE-DNS1 (conf=0.83, margin=0.61, verified=True, U=0.0)
REMEDIATION: verify DNS → failover → flush cache → restore primary
VALIDATION: SUCCESS
```

Ví dụ execution trace trong report:

```text
EXECUTION TRACE: status=executed
1. executed tool=read_observability
2. executed tool=simulated_remediation
3. executed tool=simulated_remediation
```

Ví dụ HITL chặn bước rủi ro cao:

```text
Step 2: Engage generator [risk=0.4] [HITL APPROVAL] → state=PENDING
VALIDATION: BLOCKED — not all high-risk steps approved.
```

---

## 4. ĐÁNH GIÁ HIỆU QUẢ

> Tất cả số liệu dưới đây tái lập được bằng CLI/artifact trong repo. Các kết quả
> public RCAEval được giới hạn đúng phạm vi artifact: RE1/RE2/RE3 held-out 468
> case, official BARO reproduced và các proxy baseline case-aligned; chưa tuyên
> bố vượt toàn bộ SOTA hoặc dữ liệu operator.

### 4.1. Accuracy trên simulator — và một baseline trung thực

Bảng dưới (seed=7, N=30) **bao gồm `oracle_signature`** — một baseline ~30 dòng
chỉ tra bảng chữ ký lỗi (alarm + log). Đây là điểm trung thực quan trọng nhất:

| Phương pháp | Root Acc | Fault Acc | Ghi chú |
|---|---:|---:|---|
| Most-alarm single agent | 0.0% | 3.3% | Bị alarm storm đánh lừa |
| Single-agent + retrieval | 0.0% | 60.0% | Biết fault class nhưng sai root |
| Flat majority vote | 50.0% | 50.0% | Vote không hiểu topology-causal |
| **oracle_signature (baseline tra bảng)** | **100.0%** | **100.0%** | Tra `FAULT_PROFILES` |
| **TELCO-MARCO** | **100.0%** | **100.0%** | TACG + GVL + EWAC-U |

**Nhận định thẳng thắn:** trên các kịch bản tiêu chuẩn (kể cả hard noise),
TELCO-MARCO đạt 100% nhưng **một baseline tra bảng chữ ký cũng đạt 100%**. Lý do:
generator gieo lỗi và verifier kiểm chứng dùng chung bảng `FAULT_PROFILES`, mỗi
fault class có chữ ký gốc duy nhất. **Vì vậy accuracy 100% KHÔNG phải bằng chứng
cho thấy multi-agent vượt trội ở kịch bản dễ.** Giá trị thật của hệ thống nằm ở
phần 4.2–4.4 (an toàn khi thiếu/nhiễu bằng chứng), nơi baseline tra bảng sụp đổ.

Calibration (full method): confidence trung bình khi ĐÚNG ≈ 0.87, khi SAI = 0.00.

### 4.2. Giá trị thật: an toàn khi thiếu bằng chứng (selective risk)

Risk-coverage trên `mixed_safety` (trộn hard-noise, mất root alarm, mất hẳn
root evidence; N=45, seed=7), so sánh accept theo điểm số đơn thuần với accept
qua đầy đủ EWAC-U gate:

| Policy | τ | Coverage | Risk | Precision | Unsafe accept |
|---|---:|---:|---:|---:|---:|
| score_only | 0.35 | 80.0% | 16.7% | 83.3% | 13.3% |
| **ewac_u_gated** | 0.35 | 66.7% | **0.0%** | **100.0%** | **0.0%** |
| score_only | 0.55 | 73.3% | 9.1% | 90.9% | 6.7% |
| **ewac_u_gated** | 0.55 | 66.7% | **0.0%** | **100.0%** | **0.0%** |

EWAC-U gate đổi một phần coverage để lấy **0% unsafe acceptance**; score-only thì
chấp nhận nhầm 13–17%. Risk-bound evaluation (Clopper–Pearson, calibration/test
tách rời, cal=test=45, seed=7) chọn `τ=0.35`: empirical risk 0%, **cận trên 95%
là 9.5%** (dưới ngân sách 10%); trên held-out vẫn 66.7% coverage, 100% precision,
0% unsafe.

Ablation gate (tier `missing_root_evidence`, mất cả alarm lẫn log gốc, N=30):

| Cấu hình | Wrong-accept | Hành vi |
|---|---:|---|
| Full gates | **0%** | Abstain 100%, sinh yêu cầu telemetry |
| Bỏ verification + uncertainty gate | **30%** | Accept nhầm root từ alarm downstream |

Đây là minh chứng định lượng cho đóng góp cốt lõi: **gate kiểm chứng + uncertainty
ngăn 30% chấp nhận sai trên kịch bản mất bằng chứng gốc.**

### 4.3. Khôi phục chủ động (active acquisition)

Khi root telemetry đến muộn (N=15, seed=7): bắt đầu từ incident mất hẳn bằng
chứng gốc, hệ thống abstain, dùng topology TACG để **hỏi đúng node**, provider
trả alarm gốc bị trễ, hệ thống tái chẩn đoán:

- Recovery (accept đúng root sau khi nhận dữ liệu): **100%** (15/15)
- Unsafe accept: **0%**; còn abstain: **0%**
- ~12.4 information request/incident, ~1.0 request được fulfil/incident

Vòng lặp này **không vòng tròn**: provider chỉ trả dữ liệu cho node được hỏi; nếu
hỏi sai node thì không nhận được gì. Việc chọn node dựa trên suy luận topology.

### 4.4. An toàn với lỗi đồng thời (concurrent faults)

N=20, seed=7, mỗi incident có 2 root độc lập: exact root-set 100%, phát hiện
multi-root 100%, **safe escalation 100% (20/20)**, **unsafe single-root accept
0%**. Hệ thống không “gộp đại” thành một root mà tách/escalate.

### 4.5. Public benchmark RCAEval RE1/RE2/RE3

RCAEval được import đủ 9 dataset public: 735 case, trong đó 468 held-out test
case. Official RCAEval BARO được chạy từ commit `5e96b70`, sinh 468/468
prediction và 0 failure. Các graph head official PC/CIRCA đã smoke-test được,
nhưng full run gặp FisherZ singular matrix và một số case Train Ticket nhiều
metric chạy quá lâu, nên chỉ ghi là attempted, không đưa vào bảng chính như
reproduced SOTA.

Artifact chính:
`artifacts/rcaeval-official-baro-test-results.json`.

| Phương pháp | N | Root Acc | Fault Acc | Root+Fault Acc | Coverage | Unsafe auto |
|---|---:|---:|---:|---:|---:|---:|
| Official RCAEval BARO | 468 | 49.8% | 40.2% | 27.1% | 100.0% | 50.2% |
| Multi-source BARO proxy | 468 | 69.7% | 45.1% | 35.3% | 100.0% | 30.3% |
| PC-causal | 468 | 71.2% | 44.0% | 37.0% | 100.0% | 28.8% |
| RCD-or-PC proxy | 468 | 71.2% | 44.0% | 37.0% | 100.0% | 28.8% |
| TORAI proxy | 468 | 69.7% | 45.1% | 35.3% | 100.0% | 30.3% |
| **TELCO-MARCO** | 468 | 60.5% | 40.6% | 30.6% | 3.6% | 0.9% |

So với official BARO, TELCO-MARCO tăng root accuracy **+10.7 điểm %**, CI
`[4.5, 16.7]`, McNemar `p=7.27e-4`. Fault accuracy gần như hòa (+0.4 điểm %,
CI cắt 0). So với PC-causal, TELCO-MARCO thấp hơn **10.7 điểm %** về root
accuracy. Claim đúng là **selective safety**: hệ thống chỉ auto-accept 17/468
case, precision trên accepted case 76.5%, unsafe auto toàn split 0.9%.

### 4.6. Đối chiếu tiêu chí hội đồng

| Tiêu chí | Điểm nhấn | Minh chứng tái lập |
|---|---|---|
| Độ khó | RCA telco đa nguồn, cascading, alarm storm, thiếu telemetry, safety | EDGAR, TACG, GVL, mixed_safety benchmark |
| Quy mô | End-to-end system + simulator + benchmark an toàn + SOTA-readiness/ablation aggregate + demo bundle + public RCAEval + planner distill + test suite | `cli evaluate*`, `evaluate-sota-readiness`, `evaluate-sota-ablation`, `export-demo-bundle`, `import-rcaeval`, `export-planner-distill`, ablation, test suite |
| Sáng tạo | LLM-first observation/diagnosis/arbitration-advice/counterfactual-audit/evidence-planning/remediation/risk-review + TimeAlignedObservationProfile + DiagnosticToolAudit + TACG + EWAC-U + GVL + active acquisition + AgentChainAudit + ConsensusRobustnessAudit + ProcedureFlow/SOP-DRAFT + ExecutionTrace + SLM distill + reliability arbiter | risk-coverage, RCAEval, defense card, report artifacts |
| Hoàn thiện | Chạy offline/DeepSeek/OpenAI, verdict→procedure flow→plan→sandbox execution→validation, HITL, abstain | CLI demo, HTML/TACG viz, execution trace |
| Bảo vệ | Claim trung thực: selective-safety trên RCAEval RE1/RE2/RE3 và root gain so với official BARO, chưa claim SOTA rộng | CI, McNemar, artifact JSON, ledger hạn chế LLM/operator |

---

## 5. KẾT LUẬN

Đề tài hoàn thành prototype multi-agent incident-handling cho mạng viễn thông với pipeline đầy
đủ: evidence ingestion → causal diagnosis → adversarial consensus → verification →
active acquisition → remediation → validation → operator handoff. Tính mới nằm ở việc biến RCA từ
“LLM trả lời trực tiếp” thành “**giả thuyết có thể bị phản bác**”, kiểm chứng bằng
topology, fault signature, temporal/counterfactual propagation và uncertainty gate.

**Đánh giá trung thực về kết quả:** trên kịch bản tiêu chuẩn, accuracy 100% là do
benchmark giải được bằng chữ ký lỗi (một baseline tra bảng cũng đạt 100%), nên đó
không phải bằng chứng vượt trội. Giá trị đo được và tái lập của hệ thống là **an
toàn chọn lọc**: 0% unsafe acceptance qua EWAC-U gate (so với 13–17% nếu chỉ dùng
điểm số), ngăn 30% chấp nhận sai khi mất bằng chứng gốc, khôi phục 100% khi
telemetry đến muộn, escalate an toàn 100% với lỗi đồng thời, và trên public
RCAEval held-out 468 case đạt 60.5% root / 40.6% fault / 30.6% root+fault với
3.6% coverage và 0.9% unsafe auto. Official BARO đạt 49.8% root nhưng có 50.2%
unsafe auto; PC-causal đạt 71.2% root nhưng 28.8% unsafe auto.

**Hạn chế:** (1) benchmark simulator hiện giải được bằng chữ ký lỗi do
generator/verifier dùng chung bảng profile — cần dataset thật hoặc chữ ký
nhiễu/biến dạng để thử thách hơn; (2) public result đã có RE1/RE2/RE3 và
official BARO, nhưng chưa có TAMO/FoA/mABC hoặc official PC/CIRCA full artifact
case-aligned; dữ liệu operator vẫn thiếu; (3) mapping chữ ký lỗi chủ yếu theo profile, chưa học
embedding; (4) khi mất hoàn toàn bằng chứng gốc và không có nguồn telemetry bổ
sung, hệ thống không thể (và không nên) tự kết luận.

**Hướng phát triển:** nối adapter vào FM/PM/CMDB thật; thêm published baselines
case-aligned và case study telco ẩn danh. LLM matrix thật đã có tại
`artifacts/llm-matrix.json` cho scope diagnosis/GVL single-iteration; blocker
public còn lại là payload operator đã redaction, ghi tại
`artifacts/telco-case-study.pending.json`. Thay tra bảng chữ ký bằng phân loại
học từ dữ liệu/ticket history; dùng LLM mạnh hơn cho primary diagnosis, SOP
planning, operator handoff/tool-use nhưng vẫn giữ evidence-or-abstain; mở rộng
remediation khép kín có sandbox và HITL từng bước.

---

## 6. TÀI LIỆU THAM KHẢO

[1] L. Pham et al., "RCAEval: A Benchmark for Root Cause Analysis of Microservice
Systems," 2024.

[2] L. Wang et al., "BARO: Robust Root Cause Analysis with Bayesian Online Change
Point Detection," 2024.

[3] CloudThinker / LLM-based Agents for Incident RCA — khảo sát multi-agent RCA.

[4] TAMO, mABC, Flow-of-Action, MAS-SLM — các hướng SOTA về tool-assisted,
multi-agent consensus, SOP-constrained RCA và telecom troubleshooting.

[5] 3GPP TS 28.5xx — Fault & Performance Management cho mạng 5G.
