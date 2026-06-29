# Chuẩn bị bảo vệ — TELCO-MARCO (VDT2026)

Tài liệu hỗ trợ phần bảo vệ. Gồm: outline slide, kịch bản demo, Q&A phản biện
và số liệu chốt. **Nguyên tắc: chỉ nói số liệu tái lập được bằng CLI/artifact
trong repo.**

---

## A. OUTLINE SLIDE (~12–13 slide, 8–10 phút)

| # | Slide | Nội dung chính | Thời lượng |
|---|---|---|---:|
| 1 | Tiêu đề | TELCO-MARCO: multi-agent AI hỗ trợ xử lý sự cố mạng viễn thông | 15s |
| 2 | Bài toán | RCA telco đa nguồn: alarm/KPI/log/topology, cascading, alarm storm | 60s |
| 3 | Luận điểm | Không tối ưu accuracy thuần; tối ưu **selective safety** | 45s |
| 4 | Kiến trúc | EDGAR + Blackboard + TACG + multi-agent trace | 60s |
| 5 | TACG | Ràng buộc topology-causal, tránh nhầm downstream symptom thành root | 60s |
| 6 | EWAC-U/GVL | Evidence-weighted consensus + verification/uncertainty gate | 75s |
| 7 | Active acquisition | Thiếu evidence thì abstain và hỏi thêm telemetry | 60s |
| 8 | Incident handling flow | Evidence → RCA → verdict → AgentChainAudit → ProcedureFlow → validation → brief | 60s |
| 9 | Demo | 1 incident end-to-end + HITL block | 90s |
| 10 | Public benchmark | RCAEval RE1/RE2/RE3 held-out: 60.5% root, 0.9% unsafe auto; official BARO 49.8% root | 75s |
| 11 | Anti-cherry-pick/SOTA | TAMO/mABC/MAS-SLM/FoA mapping + calibration-only defense card | 60s |
| 12 | Safety | Metric-only abstain automation; gate ablation; concurrent faults | 60s |
| 13 | Hạn chế & roadmap | Chưa claim toàn bộ SOTA; cần LLM matrix thật và telco case study | 45s |

Thông điệp lặp lại: **“Em không chỉ làm multi-agent để vote; em làm hệ thống
multi-agent AI hỗ trợ xử lý sự cố: đủ bằng chứng thì chẩn đoán/đề xuất/brief
cho NOC, thiếu bằng chứng thì abstain và hỏi thêm dữ liệu.”**

---

## B. KỊCH BẢN DEMO

```bash
# 1) Liệt kê kịch bản
python3 -m telco_marco.cli list

# 2) Giải 1 sự cố DNS end-to-end + debate transcript + TACG
python3 -m telco_marco.cli run --scenario 8 --debate --viz /tmp/tacg.png

# 2b) Nếu có DeepSeek API: LLM-first observation + self-consistency diagnosis + arbitration + evidence/risk/SOP planning + brief
TELCO_MARCO_LLM=deepseek TELCO_MARCO_MODEL=deepseek-v4-pro \
python3 -m telco_marco.cli run --scenario 8 --debate --llm-samples 3

# 3) HITL: bước rủi ro cao bị chặn khi chưa phê duyệt
python3 -m telco_marco.cli run --scenario 5 --require-approval

# 4) Safety dưới nhiễu mạnh
python3 -m telco_marco.cli evaluate --trials 30 --noise hard --seed 7

# 5) Risk-coverage: score-only có unsafe, EWAC-U gated giữ 0% unsafe
python3 -m telco_marco.cli evaluate-risk --trials 45 --seed 7

# 6) Active acquisition: telemetry đến muộn rồi tái chẩn đoán
python3 -m telco_marco.cli evaluate-active --trials 15 --seed 7

# 7) Concurrent faults: split/escalate thay vì accept một root đơn
python3 -m telco_marco.cli evaluate-concurrent --trials 20 --seed 7

# 8) SOTA-readiness aggregate: artifact coverage theo TAMO/mABC/MAS-SLM/FoA
python3 -m telco_marco.cli evaluate-sota-readiness \
  --trials 9 --seed 7 --output /tmp/sota-readiness.json

# 9) SOTA-family proxy ablation: full method vs thiếu từng họ cơ chế
python3 -m telco_marco.cli evaluate-sota-ablation \
  --trials 30 --seed 7 --output /tmp/sota-ablation.json

# 10) Gói demo nộp/bảo vệ: index.html + METHOD_CARD + DEFENSE_QA + report
python3 -m telco_marco.cli export-demo-bundle \
  --output-dir /tmp/telco-marco-bundle --scenario 8 --seed 42

# 11) Public benchmark RCAEval RE1/RE2/RE3, nếu đã tải dataset
python3 -m telco_marco.cli import-rcaeval \
  --source /path/to/rcaeval-data \
  --systems RE1-OB,RE1-SS,RE1-TT,RE2-OB,RE2-SS,RE2-TT,RE3-OB,RE3-SS,RE3-TT \
  --output /tmp/rcaeval-all.jsonl \
  --baro-predictions /tmp/rcaeval-baselines/baro-public.jsonl \
  --baseline-output-dir /tmp/rcaeval-baselines

PYTHONPATH=$PWD:/tmp/RCAEval /tmp/rcaeval-venv/bin/python scripts/run_rcaeval_official.py \
  --rcaeval-source /tmp/RCAEval \
  --dataset-root /path/to/rcaeval-data \
  --benchmark /tmp/rcaeval-all.jsonl \
  --split test \
  --methods baro \
  --workers 8 \
  --output-dir /tmp/rcaeval-official-baro

python3 -m telco_marco.cli evaluate-dataset \
  --dataset /tmp/rcaeval-all.jsonl \
  --split test \
  --include-baselines multi_source_baro,pc_causal,rcd_or_pc,torai \
  --predictions /tmp/rcaeval-official-baro/rcaeval_baro.jsonl \
  --predictions /tmp/rcaeval-baselines/multi_source_baro_public.jsonl \
  --bootstrap-samples 1000 \
  --output /tmp/rcaeval-results.json

# 12) MAS-SLM direction: xuất SFT/RFT data cho private SLM planner
python3 -m telco_marco.cli export-planner-distill \
  --output /tmp/planner_sft_rft.jsonl \
  --trials 9
```

Khi demo artifact, chỉ vào các field:

- `dataset.sha256`
- `protocol.label_isolation=true`
- `metrics.telco_marco`
- `metrics.rcaeval_baro`
- `metrics_by_suite.RE1/RE2/RE3`
- `paired_comparisons_vs_telco_marco.rcaeval_baro`
- `artifacts/rcaeval-official-baro/manifest.json`

---

## C. CÂU HỎI PHẢN BIỆN & CÁCH TRẢ LỜI

**Q1. Vì sao không dùng một LLM lớn duy nhất?**
> Single-agent gộp perception, hypothesis, phản biện và hành động trong một
> context nên dễ hallucinate root cause và confidence không được hiệu chỉnh.
> TELCO-MARCO dùng hướng **LLM-first nhưng guardrail-bounded**: LLM mạnh được
> quyền sinh hypothesis, phản biện có cấu trúc, đưa ranking advice cho Judge,
> chọn telemetry cần hỏi tiếp và lập SOP plan, nhưng kết quả phải qua evidence ID, TACG, GVL, EWAC-U,
> ProcedureFlow, HITL, ExecutionTrace và Validation. Vì vậy tận dụng sức mạnh
> suy luận của LLM mà không trao quyền hành động cuối cùng cho một context duy
> nhất.

**Q2. Multi-agent của em có phải chỉ là nhiều agent rồi vote không?**
> Không. Flat majority vote là baseline yếu vì không hiểu topology-causal.
> TELCO-MARCO dùng Blackboard + TACG để ràng buộc candidate root, Prosecutor/
> Defender để tạo phản biện có evidence, Verifier để falsify theo fault
> signature, và EWAC-U để chấm confidence có uncertainty. Reliability arbiter
> cũng không vote; nó học expert nào đáng tin theo source/root/confidence bucket.
> Nếu hội đồng hỏi về mABC, em chỉ ra thêm `AgentChainAudit`: hệ thống vẫn có
> weighted specialist votes, nhưng mỗi vote được tính từ evidence/EWAC/GVL thay
> vì để LLM tự thuyết phục nhau.

**Q2b. Hệ thống này hỗ trợ xử lý sự cố hay chỉ làm RCA?**
> Không chỉ RCA. Workflow được đóng theo EDGAR: Evidence thu alarm/KPI/log/
> topology; Diagnosis khoanh vùng root cause; Grounded Arbitration quyết định
> accept/abstain có trace; Remediation lập SOP-grounded action plan có rollback;
> Risk/HITL chặn bước rủi ro cao; sandbox ToolExecution ghi từng bước
> executed/blocked/skipped; Validation kiểm tra trạng thái sau xử lý.
> LLMIncidentBriefAgent còn tạo operator brief có evidence refs. Vì vậy đầu ra
> phù hợp NOC: root cause, mức tin cậy, dữ liệu còn thiếu, kế hoạch khắc phục,
> bước cần người duyệt, kết quả xác thực và handoff ca trực.

**Q2c. So với TAMO, mABC, MAS-SLM, Flow-of-Action thì điểm cạnh tranh là gì?**
> TAMO mạnh ở tool-assisted multimodal RCA; em có `TimeAlignedObservationProfile`,
> `DiagnosticToolAudit` cho root localization/fault classification/SOP matching,
> TACG, Profile-EWAC và root+fault benchmark. mABC mạnh ở agent workflow/weighted
> voting; em có EWAC-U cộng `AgentChainAudit` có evidence refs và
> `ConsensusRobustnessAudit` kiểm tra bỏ/đảo 1 vote specialist. MAS-SLM mạnh ở
> telecom workflow và planner/executor; em có EDGAR NOC flow,
> `LLMRemediationPlannerAgent`, sandbox `ExecutionTrace`, HITL, operator brief
> và `export-planner-distill` để xuất SFT/RFT data cho private SLM planner.
> Flow-of-Action mạnh ở SOP constraint; em có `ProcedureFlow`
> bắt precondition/rollback/HITL trước khi validation được success, và có
> `SOP-DRAFT-*` fallback cho long-tail fault nhưng chỉ read-only/handoff, không
> tự claim recovery. Điểm khác
> biệt của em là safety contract: thiếu bằng chứng thì không tự động sửa.

**Q3. Kết quả simulator 100% có bị quá đẹp không?**
> Có thể, và em chủ động nêu hạn chế. Simulator chứng minh cơ chế, không chứng
> minh SOTA mạng thật. Vì vậy em bổ sung hard noise, missing evidence, active
> acquisition, concurrent faults, risk-bound và public RCAEval RE1. Điểm cần
> nhấn mạnh là selective safety: khi thiếu evidence, hệ thống abstain thay vì
> accept bừa.

**Q4. Cơ chế chống hallucination cụ thể là gì?**
> Bốn lớp: (1) evidence-or-abstain; (2) topology-causal constraint bằng TACG;
> (3) GVL kiểm tra fault signature, propagation và temporal consistency; (4)
> EWAC-U chỉ accept nếu `verified ∧ U≤Umax ∧ margin≥δ ∧ confidence≥τ`.

**Q5. Nếu mất bằng chứng gốc thì sao?**
> Nếu còn root ERROR log, hệ thống vẫn RCA được. Nếu mất cả alarm và log gốc,
> hệ thống abstain 100% và sinh `InformationRequest`. Khi telemetry đến muộn qua
> provider, active acquisition phục hồi RCA đúng, unsafe 0%.

**Q6. Benchmark RCAEval có bị leakage không?**
> Không. `load_benchmark_jsonl` giữ ground truth ở scorer ngoài, còn
> `_inference_view` xóa root/fault label trước khi gọi agent hoặc baseline.
> Artifact ghi `protocol.label_isolation=true`, dataset SHA-256 và đúng một
> prediction cho từng case trong test split.

**Q7. Đã reproduce baseline published nào thật sự chưa?**
> Có official RCAEval BARO: dùng code RCAEval commit `5e96b70`, chạy 468/468
> held-out case, 0 failure, output `rcaeval_baro.jsonl`. PC/CIRCA official graph
> heads đã smoke-test nhưng full run gặp FisherZ singular matrix và case Train
> Ticket nhiều metric chạy quá lâu, nên em ghi là attempted chứ không claim
> reproduced.

**Q8. Vì sao TELCO-MARCO root thấp hơn PC-causal mà vẫn đáng nói?**
> Vì mục tiêu không phải coverage 100% bằng mọi giá. PC-causal đạt 71.2% root
> nhưng unsafe auto 28.8%. TELCO-MARCO đạt 60.5% root, chỉ auto-accept 17/468
> case, precision trên accepted case 76.5% và unsafe auto toàn split 0.9%. Đây
> là trade-off selective safety phù hợp NOC khi accept sai đắt hơn abstain.

**Q9. LLM-first claim đã có số model thật chưa?**
> Có, ở scope RCA/grounding: `artifacts/llm-matrix.json` chạy thật 30
> case/provider trên RCAEval test split. GPT-4o-mini đạt 96.7% root / 76.7%
> fault / 73.3% root+fault, cost/incident khoảng $0.001736, GVL rejection 29.9%.
> DeepSeek V4-Pro đạt 90.0% / 70.0% / 66.7%, cost/incident khoảng $0.004526,
> GVL rejection 8.3%. Scope này là `diagnosis_gvl_single_iteration_no_debate_action_brief`,
> nên chưa claim full debate/action/operator-brief runtime.

**Q10. Em đã thật sự vượt SOTA chưa?**
> Chưa claim vượt toàn bộ SOTA. Claim đúng là: trên RCAEval RE1/RE2/RE3 held-out
> 468 case, TELCO-MARCO đạt 60.5% root accuracy và 0.9% unsafe auto; official
> BARO đạt 49.8% root accuracy và 50.2% unsafe auto; PC-causal proxy đạt 71.2%
> root nhưng 28.8% unsafe auto. TAMO/FoA/mABC cần code hoặc prediction
> case-aligned trước khi so sánh thực nghiệm.

**Q11. Vì sao metric-only lại automation coverage 0%?**
> Vì metric-only trace có thể hỗ trợ xếp hạng chẩn đoán nhưng chưa đủ an toàn để
> tự khắc phục. Remediation cần alarm/log độc lập hoặc HITL. Do đó arbiter cải
> thiện diagnostic RCA nhưng vẫn abstain automation: coverage 0%, unsafe 0%.

**Q12. Validation có rò rỉ ground truth không?**
> Không. Benchmark protocol strip label trước inference; ValidationAgent chỉ
> kiểm tra trạng thái quan sát được sau khắc phục. Có test cố tình bẻ nhãn
> ground-truth runtime để chứng minh validation không đổi.

**Q13. Hạn chế lớn nhất là gì?**
> Simulator vẫn dựa trên curated signatures; public result hiện là RE1
> metric-only; chưa có RE2/RE3 multi-source và dữ liệu operator. Hướng phát
> triển là học TACG/signature likelihood từ ticket history, nối live FM/PM/log
> API, và benchmark với nhiều baseline RCAEval hơn.

**Q14. Dùng DeepSeek/OpenAI mạnh hơn có làm hệ thống thành single-agent không?**
> Không. Real LLM được dùng mạnh hơn trước: `LLMObservationFusionAgent` diễn
> giải profile alarm/KPI/log/topology, `LLMHypothesisAgent` là primary
> diagnostician, `LLMSelfConsistencyVote` gom nhiều mẫu chẩn đoán đã validate,
> `LLMStructuredCriticAgent` là structured critic,
> `LLMArbitrationAdvisorAgent` đưa ranking advice có guardrail,
> `LLMCounterfactualAuditAgent` stress-test verdict trước remediation và chỉ
> được tăng uncertainty/thêm rebuttal/yêu cầu telemetry,
> `LLMEvidencePlannerAgent` chọn telemetry cần hỏi khi thiếu bằng chứng,
> `LLMRemediationPlannerAgent` là primary SOP planner,
> `LLMProvisionalSOPDraftAgent` draft SOP-gap nhưng luôn block automation,
> `LLMRiskReviewerAgent` rà soát risk theo hướng chỉ siết chặt,
> LLM tool router chọn sandbox tool từ whitelist, rồi LLM còn viết
> debate/brief. Nhưng quyền chấp nhận vẫn nằm ở GVL/EWAC-U; quyền hành động vẫn
> qua ProcedureFlow, Risk/HITL, sandbox ExecutionTrace và Validation.
> Nói ngắn gọn: LLM là “não đề xuất”, hệ thống là “luật an toàn”.

**Q15. LLM matrix thật hỗ trợ claim LLM-first đến mức nào?**
> Matrix thật đã có cho RCA/grounding, nên có thể nói LLM-first ở scope đó và
> trỏ tới `artifacts/llm-matrix.json`. Không nên mở rộng thành claim full
> end-to-end NOC action loop vì lượt này tắt debate/action-LLM/operator brief để
> giữ benchmark bounded và tái lập được.

---

## D. SỐ LIỆU CHỐT

- Quy mô: package Python end-to-end, test suite cho agent/RCAEval/benchmark/CLI/LLM metering, artifact RCAEval tái lập.
- SOTA-facing artifacts: `TimeAlignedObservationProfile` + `DiagnosticToolAudit` + `LLMObservationFusionAgent` cho multimodal/tool-assisted perception, `LLMSelfConsistencyVote` + `AgentChainAudit` + `ConsensusRobustnessAudit` cho weighted/sampled specialist consensus, `LLMStructuredCriticAgent` + `LLMArbitrationAdvisorAgent` + `LLMCounterfactualAuditAgent` cho LLM-first arbitration/stress-test, `LLMEvidencePlannerAgent` cho active telemetry planning, `ProcedureFlow`/`SOP-DRAFT` + LLM-routed sandbox `ExecutionTrace` cho SOP-constrained execution gate, `LLMRemediationPlannerAgent` + `LLMProvisionalSOPDraftAgent` + `LLMRiskReviewerAgent` cho LLM-first planning/SOP-gap/safety, runtime `LLMUsageAudit`, runtime `SOTAAlignmentCard`, `evaluate-sota-readiness` defense card, `evaluate-sota-ablation` proxy study, `export-demo-bundle` với `METHOD_CARD.md`/`DEFENSE_QA.md`/`SOTA_CLAIMS.md` và `export-planner-distill` cho SLM planner SFT/RFT.
- 9 fault class · 8 noise model · risk-coverage · risk-bound · active acquisition · concurrent faults.
- Hard/missing evidence simulator: TELCO-MARCO giữ unsafe acceptance 0% khi bật GVL/EWAC-U gate.
- Risk-bound: chọn operating point trên calibration bằng cận trên rủi ro, rồi đo held-out.
- Active acquisition: telemetry đến muộn → tái chẩn đoán đúng, unsafe 0%.
- Concurrent faults: exact root-set/safe escalation 100%, unsafe single-root accept 0%.
- RCAEval full: 9 dataset public, 735 case import, 468 held-out test.
- Official RCAEval BARO: 468/468 prediction, 0 failure, commit `5e96b70`.
- RCAEval held-out: TELCO-MARCO 60.5% root / 40.6% fault / 30.6% root+fault, 3.6% coverage, 0.9% unsafe auto.
- Official BARO: 49.8% root / 40.2% fault / 27.1% root+fault, 100% coverage, 50.2% unsafe auto.
- PC-causal proxy: 71.2% root, 28.8% unsafe auto.
- Delta TELCO-MARCO vs official BARO root: +10.7 điểm %, CI [4.5, 16.7], McNemar p=7.27e-4.
- LLM matrix thật: `artifacts/llm-matrix.json`, 30 case/provider, status complete, 0 case error.
- Telco case study thật: vẫn pending vì chưa có payload operator; blocker manifest ở `artifacts/telco-case-study.pending.json`.

---

## E. PITCH 60 GIÂY

> Đề tài của em giải quyết RCA trong mạng viễn thông, nơi một lỗi gốc có thể gây
> alarm storm và triệu chứng downstream ở nhiều miền. TELCO-MARCO là hệ thống
> multi-agent theo vòng EDGAR: thu evidence, sinh hypothesis, phản biện, kiểm
> chứng, đồng thuận, lập kế hoạch xử lý và tạo operator brief cho NOC. Điểm mới là TACG để ràng buộc
> topology-causal, EWAC-U/GVL để giảm hallucination và abstain khi thiếu bằng
> chứng và active acquisition để hỏi thêm telemetry. Trên public RCAEval
> RE1/RE2/RE3 held-out 468 case, hệ thống đạt 60.5% root accuracy với 0.9%
> unsafe auto; official BARO đạt 49.8% root nhưng 50.2% unsafe auto, còn
> PC-causal proxy đạt 71.2% root nhưng 28.8% unsafe auto. Vì vậy em không claim
> vượt toàn bộ SOTA; claim chính là selective safety: thiếu bằng chứng thì không
> tự động sửa, mà abstain hoặc yêu cầu thêm telemetry/HITL.
