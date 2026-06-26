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
trúc EDGAR, cài đặt package Python khoảng **9.154 dòng**, viết **1.700 dòng test**
(tổng **79 hàm test** trên 5 file), xây dựng simulator
telco, các benchmark an toàn, adapter dữ liệu, CLI/demo, HTML report và tài liệu
bảo vệ.

---

## 2. NỘI DUNG VÀ PHƯƠNG PHÁP

### 2.1. Kiến trúc hệ thống

TELCO-MARCO tuân theo vòng lặp **EDGAR**: Evidence → Diagnosis → Grounded
Arbitration → Remediation.

```text
Orchestration: Coordinator / EDGAR state machine
Perception:    Alarm · KPI · Log · Topology agents       → typed Evidence
Reasoning:     Causal Analyst · Hypothesis Generator
               Prosecutor · Defender · Verifier (GVL)
               Evidence Acquisition Agent                → telemetry requests
Consensus:     Judge (EWAC-U) · Reliability Arbiter       → Verdict / Abstain
Knowledge:     SOP Retriever · Ticket-History Retriever
Action:        Remediation Planner · Risk/Safety (HITL) · Validation
Blackboard:    TACG + Evidence + Hypothesis + debate transcript + trace
```

Các tác tử không chat tự do mà đọc/ghi qua **Blackboard**, nên mọi kết luận đều
trả lời được: ai tạo ra, dựa trên evidence nào, ở vòng lặp nào.

Để bám đúng mục tiêu **hỗ trợ xử lý sự cố mạng viễn thông**, mỗi pha EDGAR được
thiết kế tương ứng một bước trong workflow NOC:

| Bước xử lý sự cố | Agent/chức năng chính | Đầu ra vận hành |
|---|---|---|
| Thu thập tín hiệu | Alarm/KPI/Log/Topology agents | Evidence có ID, timestamp, node, modality |
| Khoanh vùng nguyên nhân | TACG + Causal Analyst + Hypothesis Generator | Danh sách root-cause hypothesis có causal path |
| Kiểm chứng trước khi hành động | Prosecutor/Defender/Verifier + EWAC-U | Verdict accept/abstain kèm confidence, uncertainty, lý do |
| Thiếu dữ liệu | Evidence Acquisition Agent | `InformationRequest` hỏi đúng telemetry cần bổ sung |
| Khắc phục an toàn | SOP Retriever + Planner + Risk/HITL + Validation | Action plan có rollback, approval state, kết quả xác thực |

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
- **Reliability-Calibrated Expert Arbiter:** học từ calibration/history xem RCA
  expert nào đáng tin theo source, predicted root và confidence bucket; dùng
  Wilson lower bound để tránh overfit bucket nhỏ, rồi đóng băng policy trên
  held-out test.
- **Calibration-only Shortlist Reranker:** với metric-only public trace, root
  đúng thường nằm trong top-k nhưng không phải top-1; reranker học trên
  calibration split độ tin cậy của ứng viên theo source/root/fault/rank, chọn
  lại root trong shortlist mà không dùng nhãn test.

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
  OpenAI/DeepSeek API qua biến môi trường.
- NetworkX cho TACG; CLI, Streamlit, HTML report, PNG visualization.
- Adapter FM/PM/CMDB JSON; `BufferedTelemetryProvider` mô phỏng dữ liệu đến muộn.
- Protocol benchmark JSONL: xóa ground truth trước inference, ghi SHA-256 dataset.

---

## 3. KẾT QUẢ THỰC HIỆN

| Thành phần | Kết quả |
|---|---|
| Hệ thống agent | Orchestrator, Blackboard, TACG, EWAC-U, GVL, debate, planner, validation, evidence acquisition |
| Simulator telco | 9 fault classes (transport, cell, core NF, PRB, fibre, power, config, NG signalling, DNS) |
| Noise model | 8 mô hình + hard composite (dropped alarm, duplicate storm, clock skew, …) |
| Safety | Abstain khi thiếu bằng chứng, HITL per-step, rollback, validation không đọc ground truth |
| Benchmark | risk-coverage, statistical risk-bound, active acquisition, concurrent-fault, JSONL protocol |
| Public RCAEval | RE1 OB/SS/TT adapter, BARO-compatible predictions, reliability-calibrated expert arbiter |
| Demo | CLI `run / evaluate / evaluate-active / evaluate-risk / evaluate-concurrent`, HTML report, TACG viz |
| Kiểm thử | 79 hàm test/5 file, tất cả pass |

Ví dụ end-to-end (sự cố DNS):

```text
VERDICT: ACCEPT CORE-DNS1 (conf=0.83, margin=0.61, verified=True, U=0.0)
REMEDIATION: verify DNS → failover → flush cache → restore primary
VALIDATION: SUCCESS
```

Ví dụ HITL chặn bước rủi ro cao:

```text
Step 2: Engage generator [risk=0.4] [HITL APPROVAL] → state=PENDING
VALIDATION: BLOCKED — not all high-risk steps approved.
```

---

## 4. ĐÁNH GIÁ HIỆU QUẢ

> Tất cả số liệu dưới đây tái lập được bằng CLI/artifact trong repo. Các kết quả
> public RCAEval được giới hạn đúng phạm vi: RE1 metric-only và BARO-compatible
> baseline, chưa tuyên bố vượt toàn bộ SOTA.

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

### 4.5. Public benchmark RCAEval RE1

Trên RCAEval RE1 metric-only, hệ thống dùng Profile-EWAC để xếp hạng root và
**abstain automation** vì thiếu alarm/log độc lập. Đầu tiên, trên OB+SS
(150 held-out test case), TELCO-MARCO Profile-EWAC đạt **84.0%** root accuracy
so với **78.0%** của BARO public baseline; delta +6.0 điểm %, paired bootstrap
CI `[0.7, 11.3]`, exact McNemar `p=0.049`.

Để khai thác cả OB+SS+TT (225 held-out test case), hệ thống thêm
**calibration-CV-selected shortlist reranker** cho TELCO-MARCO: chọn cấu hình
trên calibration split rồi chọn lại root trong top-5 bằng combined log-odds trên
`source_root_fault`, `source_root`, `source_rank`. Sau đó
Reliability-Calibrated Expert Arbiter chọn giữa BARO-compatible, TELCO-MARCO gốc
và TELCO-MARCO reranked:

| Phương pháp | Root Acc | Fault Acc | Coverage automation | Unsafe auto-accept |
|---|---:|---:|---:|---:|
| BARO-compatible | 73.3% | 56.0% | 100.0% | 26.7% |
| TELCO-MARCO Profile-EWAC | 75.6% | 54.2% | 0.0% | 0.0% |
| TELCO-MARCO reranked | 86.2% | 55.6% | 0.0% | 0.0% |
| **Reliability-Calibrated Expert Arbiter** | **88.0%** | **55.6%** | **0.0%** | **0.0%** |

So với BARO-compatible, arbiter tăng **+14.7 điểm %**, CI `[8.9, 20.4]`,
McNemar `p≈1.96e-6`; so với TELCO-MARCO gốc, tăng **+12.4 điểm %**, CI
`[7.6, 17.3]`, `p≈4.26e-6`; so với reranker standalone, tăng **+1.8 điểm %**,
CI `[0.4, 3.6]`, McNemar `p=0.125`. Artifact benchmark ghi
`profile_reranker_policy`, `profile_reranker_policy_selection`,
`profile_reranker_shortlist_audit`, `arbiter_selection_summary`,
`policy_sensitivity_audit`,
`operating_point_sensitivity_audit` và
`arbiter_defense_card`; mode `auto` chọn policy
bằng 5-fold CV chỉ trên calibration split, đạt 86.2% root accuracy, vẫn cao hơn
BARO-compatible 73.3% (`p≈8.17e-5`). Claim được giới hạn: **vượt
BARO-compatible trên RE1 metric-only**, chưa tuyên bố vượt toàn bộ SOTA trên
RE2/RE3/operator.

### 4.6. Đối chiếu tiêu chí hội đồng

| Tiêu chí | Điểm nhấn | Minh chứng tái lập |
|---|---|---|
| Độ khó | RCA telco đa nguồn, cascading, alarm storm, thiếu telemetry, safety | EDGAR, TACG, GVL, mixed_safety benchmark |
| Quy mô | End-to-end system + simulator + benchmark an toàn + public RCAEval + 79 test | `cli evaluate*`, `import-rcaeval`, ablation, test suite |
| Sáng tạo | TACG + EWAC-U + GVL + active acquisition + reliability arbiter (không phải voting) | risk-coverage, RCAEval, defense card |
| Hoàn thiện | Chạy offline/LLM, verdict→plan→validation, HITL, abstain | CLI demo, HTML/TACG viz |
| Bảo vệ | Claim trung thực: vượt BARO-compatible trên RE1 metric-only, chưa claim SOTA rộng | CI, McNemar, sensitivity audits, `arbiter_defense_card`, hạn chế RE2/RE3/operator |

---

## 5. KẾT LUẬN

Đề tài hoàn thành prototype multi-agent RCA cho mạng viễn thông với pipeline đầy
đủ: evidence ingestion → causal diagnosis → adversarial consensus → verification →
active acquisition → remediation → validation. Tính mới nằm ở việc biến RCA từ
“LLM trả lời trực tiếp” thành “**giả thuyết có thể bị phản bác**”, kiểm chứng bằng
topology, fault signature, temporal/counterfactual propagation và uncertainty gate.

**Đánh giá trung thực về kết quả:** trên kịch bản tiêu chuẩn, accuracy 100% là do
benchmark giải được bằng chữ ký lỗi (một baseline tra bảng cũng đạt 100%), nên đó
không phải bằng chứng vượt trội. Giá trị đo được và tái lập của hệ thống là **an
toàn chọn lọc**: 0% unsafe acceptance qua EWAC-U gate (so với 13–17% nếu chỉ dùng
điểm số), ngăn 30% chấp nhận sai khi mất bằng chứng gốc, khôi phục 100% khi
telemetry đến muộn, escalate an toàn 100% với lỗi đồng thời, và đạt 88.0% root
accuracy trên public RCAEval RE1 OB+SS+TT so với 73.3% của BARO-compatible.

**Hạn chế:** (1) benchmark simulator hiện giải được bằng chữ ký lỗi do
generator/verifier dùng chung bảng profile — cần dataset thật hoặc chữ ký
nhiễu/biến dạng để thử thách hơn; (2) public result mới là RCAEval RE1
metric-only và mới so với BARO-compatible, chưa phải RE2/RE3 multi-source hoặc
dữ liệu operator; (3) mapping chữ ký lỗi chủ yếu theo profile, chưa học
embedding; (4) khi mất hoàn toàn bằng chứng gốc và không có nguồn telemetry bổ
sung, hệ thống không thể (và không nên) tự kết luận.

**Hướng phát triển:** nối adapter vào FM/PM/CMDB thật; mở rộng RCAEval
RE2/RE3 và thêm published baselines; thay tra bảng chữ ký bằng phân loại học từ dữ liệu; mở rộng remediation
khép kín có sandbox và HITL từng bước.

---

## 6. TÀI LIỆU THAM KHẢO

[1] L. Pham et al., "RCAEval: A Benchmark for Root Cause Analysis of Microservice
Systems," 2024.

[2] L. Wang et al., "BARO: Robust Root Cause Analysis with Bayesian Online Change
Point Detection," 2024.

[3] CloudThinker / LLM-based Agents for Incident RCA — khảo sát multi-agent RCA.

[4] mABC, TAMO, Flow-of-Action — các hệ multi-agent/consensus cho RCA.

[5] 3GPP TS 28.5xx — Fault & Performance Management cho mạng 5G.
