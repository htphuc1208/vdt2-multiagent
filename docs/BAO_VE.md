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
| 8 | Incident handling flow | Evidence → RCA → verdict → plan → HITL → validation | 60s |
| 9 | Demo | 1 incident end-to-end + HITL block | 90s |
| 10 | Public benchmark | RCAEval RE1 OB+SS+TT: arbiter 88.0% vs BARO-compatible 73.3% | 75s |
| 11 | Anti-cherry-pick | `auto` policy chọn bằng calibration-only CV, defense card artifact | 60s |
| 12 | Safety | Metric-only abstain automation; gate ablation; concurrent faults | 60s |
| 13 | Hạn chế & roadmap | Chưa claim toàn bộ SOTA; cần RE2/RE3/operator data | 45s |

Thông điệp lặp lại: **“Em không chỉ làm multi-agent để vote; em làm hệ thống
selective RCA: đủ bằng chứng thì chẩn đoán/đề xuất, thiếu bằng chứng thì abstain
và hỏi thêm dữ liệu.”**

---

## B. KỊCH BẢN DEMO

```bash
# 1) Liệt kê kịch bản
python3 -m telco_marco.cli list

# 2) Giải 1 sự cố DNS end-to-end + debate transcript + TACG
python3 -m telco_marco.cli run --scenario 8 --debate --viz /tmp/tacg.png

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

# 8) Public benchmark RCAEval RE1 OB+SS+TT, nếu đã tải dataset
python3 -m telco_marco.cli import-rcaeval \
  --source /path/to/rcaeval-data \
  --systems RE1-OB,RE1-SS,RE1-TT \
  --output /tmp/re1-ob-ss-tt.jsonl \
  --baro-predictions /tmp/baro.jsonl

python3 -m telco_marco.cli evaluate-calibrated-arbiter \
  --dataset /tmp/re1-ob-ss-tt.jsonl \
  --predictions /tmp/baro.jsonl \
  --policy-granularity source_root_confidence \
  --bootstrap-samples 10000 \
  --output /tmp/arbiter.json

# 9) Anti-cherry-pick audit: chọn policy bằng calibration-only CV
python3 -m telco_marco.cli evaluate-calibrated-arbiter \
  --dataset /tmp/re1-ob-ss-tt.jsonl \
  --predictions /tmp/baro.jsonl \
  --policy-granularity auto \
  --bootstrap-samples 10000 \
  --output /tmp/arbiter-auto.json
```

Khi demo artifact, chỉ vào các field:

- `arbiter_defense_card.policy_selection.uses_heldout_test_labels=false`
- `policy_selection.selection_method`
- `arbiter_selection_summary`
- `policy_sensitivity_audit`
- `operating_point_sensitivity_audit`
- `safety_position.automation_coverage=0`

---

## C. CÂU HỎI PHẢN BIỆN & CÁCH TRẢ LỜI

**Q1. Vì sao không dùng một LLM lớn duy nhất?**
> Single-agent gộp perception, hypothesis, phản biện và hành động trong một
> context nên dễ hallucinate root cause và confidence không được hiệu chỉnh.
> TELCO-MARCO tách agent theo vai trò: perception → causal analyst → debate →
> verifier → EWAC-U judge → planner/validation. LLM có thể hỗ trợ reasoning,
> nhưng quyết định phải qua evidence ID, TACG, GVL và uncertainty gate.

**Q2. Multi-agent của em có phải chỉ là nhiều agent rồi vote không?**
> Không. Flat majority vote là baseline yếu vì không hiểu topology-causal.
> TELCO-MARCO dùng Blackboard + TACG để ràng buộc candidate root, Prosecutor/
> Defender để tạo phản biện có evidence, Verifier để falsify theo fault
> signature, và EWAC-U để chấm confidence có uncertainty. Reliability arbiter
> cũng không vote; nó học expert nào đáng tin theo source/root/confidence bucket.

**Q2b. Hệ thống này hỗ trợ xử lý sự cố hay chỉ làm RCA?**
> Không chỉ RCA. Workflow được đóng theo EDGAR: Evidence thu alarm/KPI/log/
> topology; Diagnosis khoanh vùng root cause; Grounded Arbitration quyết định
> accept/abstain có trace; Remediation lập SOP-grounded action plan có rollback;
> Risk/HITL chặn bước rủi ro cao; Validation kiểm tra trạng thái sau xử lý.
> Vì vậy đầu ra phù hợp NOC: root cause, mức tin cậy, dữ liệu còn thiếu, kế
> hoạch khắc phục, bước cần người duyệt và kết quả xác thực.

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

**Q6. Reliability arbiter có phải ensemble trick để tăng điểm không?**
> Không. Ensemble thường trộn/vote đầu ra. Arbiter là một consensus-side agent
> có trace: nó học độ tin cậy của từng expert RCA theo source, predicted root và
> confidence bucket trên calibration/history, dùng Wilson lower bound để tránh
> overfit bucket nhỏ, rồi đóng băng policy trên test. Artifact ghi rõ mỗi quyết
> định dựa trên source-root hay source-confidence bucket nào.

**Q7. Có phải em chọn policy arbiter sau khi nhìn test không?**
> Policy chính `source_root_confidence` là design prior dễ hiểu trong NOC: độ tin
> cậy phụ thuộc miền/source, root expert dự đoán và confidence đã calibration.
> Để chống nghi ngờ cherry-pick, em thêm `--policy-granularity auto`: nó chọn
> policy bằng 5-fold CV chỉ trên calibration split, rồi mới fit lại trên toàn bộ
> calibration và chấm test. Sau khi thêm shortlist reranker, auto chọn policy
> đơn giản `source`, đạt 86.2% root accuracy, vẫn hơn BARO-compatible 73.3% với
> delta +12.9 điểm %, CI [6.7, 19.1], McNemar p≈8.17e-5. Artifact
> `arbiter_defense_card` ghi rõ
> `uses_heldout_test_labels=false`.

**Q8. Vì sao thêm shortlist reranker? Có phải dùng nhãn test không?**
> Không dùng nhãn test. Trên public metric-only trace, TELCO-MARCO thường đưa
> root đúng vào top-k nhưng không luôn ở top-1: top-3 recall đạt 92.4%, top-5
> đạt 97.8% trong artifact `profile_reranker_shortlist_audit`. Reranker chọn
> cấu hình bằng calibration-CV, rồi dùng combined log-odds trên
> `source_root_fault`, `source_root`, `source_rank` để chọn lại trong top-5 của
> held-out case. Standalone reranker đạt 86.2%, sau đó arbiter dùng nó như một
> expert có trace.

**Q9. Vì sao policy chính là `source_root_confidence`?**
> Artifact `policy_sensitivity_audit` cho thấy: `source=86.2%`,
> `source_root=86.7%`, `source_confidence=84.9%`,
> `source_root_confidence=88.0%`. Nghĩa là root-context là tín hiệu chính;
> confidence-only không đủ; confidence hữu ích khi được hiệu chỉnh cùng source
> và root. Với external baseline không có confidence thật (`confidence=0.0`),
> arbiter coi đó là missing chứ không biến thành bucket confidence giả. Đây là
> ablation dễ giải thích, không phải magic.

**Q10. Em đã thật sự vượt SOTA chưa?**
> Em không nói quá. Claim đúng là: trên RCAEval RE1 metric-only OB+SS+TT, với
> BARO-compatible prediction file, Reliability-Calibrated Expert Arbiter đạt
> 88.0% root accuracy so với 73.3% của BARO-compatible; delta +14.7 điểm %,
> CI [8.9, 20.4], McNemar p≈1.96e-6. Em chưa tuyên bố vượt toàn bộ SOTA vì chưa
> đánh giá RE2/RE3 multi-source, nhiều published baseline khác hoặc dữ liệu
> operator thật.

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

---

## D. SỐ LIỆU CHỐT

- Quy mô: ~9.154 dòng package, ~1.700 dòng test; **79 test pass**.
- 9 fault class · 8 noise model · risk-coverage · risk-bound · active acquisition · concurrent faults.
- Hard/missing evidence simulator: TELCO-MARCO giữ unsafe acceptance 0% khi bật GVL/EWAC-U gate.
- Risk-bound: chọn operating point trên calibration bằng cận trên rủi ro, rồi đo held-out.
- Active acquisition: telemetry đến muộn → tái chẩn đoán đúng, unsafe 0%.
- Concurrent faults: exact root-set/safe escalation 100%, unsafe single-root accept 0%.
- RCAEval RE1 OB+SS: TELCO-MARCO Profile-EWAC 84.0% root vs BARO 78.0%, McNemar p=0.049.
- RCAEval RE1 OB+SS+TT: reranker 86.2% root; reliability arbiter 88.0% root / 55.6% fault; BARO-compatible 73.3% / 56.0%; TELCO base 75.6% / 54.2%.
- Delta arbiter vs BARO: +14.7 điểm %, CI [8.9, 20.4], McNemar p≈1.96e-6.
- Delta arbiter vs reranker standalone: +1.8 điểm %, CI [0.4, 3.6], McNemar p=0.125.
- Auto audit: `auto → source`, 86.2% root, vẫn hơn BARO 73.3%, McNemar p≈8.17e-5.
- Metric-only automation: coverage 0%, unsafe 0% vì yêu cầu alarm/log độc lập hoặc HITL trước remediation.

---

## E. PITCH 60 GIÂY

> Đề tài của em giải quyết RCA trong mạng viễn thông, nơi một lỗi gốc có thể gây
> alarm storm và triệu chứng downstream ở nhiều miền. TELCO-MARCO là hệ thống
> multi-agent theo vòng EDGAR: thu evidence, sinh hypothesis, phản biện, kiểm
> chứng, đồng thuận và lập kế hoạch xử lý. Điểm mới là TACG để ràng buộc
> topology-causal, EWAC-U/GVL để giảm hallucination và abstain khi thiếu bằng
> chứng, active acquisition để hỏi thêm telemetry, shortlist reranker để chọn
> lại root trong top-k bằng calibration, và reliability arbiter để chọn đúng
> expert RCA theo source/root/confidence đã calibration. Trên public
> RCAEval RE1 OB+SS+TT, arbiter đạt 88.0% root accuracy so với 73.3% của
> BARO-compatible, với kiểm định paired có ý nghĩa; nhưng em vẫn không claim
> SOTA rộng vì mới là RE1 metric-only. Giá trị chính của hệ thống là chẩn đoán
> có trace và an toàn: thiếu bằng chứng thì không tự động sửa, mà abstain hoặc
> yêu cầu thêm telemetry/HITL.
