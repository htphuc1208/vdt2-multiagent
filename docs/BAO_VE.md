# Gợi ý bảo vệ TELCO-MARCO

## Pitch 30 giây

TELCO-MARCO là diagnostic copilot cho NOC viễn thông. Hệ thống gom telemetry,
LLM đề xuất và kiểm chứng root cause, tự hỏi thêm dữ liệu khi thiếu, truy hồi SOP
đã phê duyệt và bàn giao báo cáo cho kỹ sư. Điểm khoa học là kết hợp evidence
grounding, causal topology, multi-agent arbitration và conclusive-triage policy
được chọn bằng cận rủi ro Clopper-Pearson.

## Demo nên trình bày

1. Mở incident có đủ telemetry và chỉ ra `conclusive_triage`, evidence refs và
   SOP recommendations.
2. Mở incident thiếu root telemetry; chỉ ra `InformationRequest` và vòng lặp
   chẩn đoán lại.
3. Cho telemetry provider unavailable; chỉ ra brief `inconclusive` với manual
   NOC checks.
4. Mở policy JSON, calibration metrics và held-out metrics.

## Câu hỏi phản biện

### EWAC-U có phải công thức tối ưu không?

Không. EWAC-U là interpretable monotone score. Operating point được chọn bằng
constrained empirical risk calibration, còn safety gate vẫn cố định. Bài báo
không gọi raw score là calibrated probability.

### Coverage thấp có nghĩa hệ thống vô dụng không?

Không nên đồng nhất selective conclusive coverage với khả năng hỗ trợ NOC. Với
ca chưa đủ chắc chắn, hệ thống vẫn chủ động hỏi telemetry và tạo hướng dẫn điều
tra. Con số conclusive chỉ được nâng nếu calibration split thỏa CP bound; không
hạ threshold để làm đẹp metric.

### Vì sao dùng Clopper-Pearson?

Vì cần cận trên accepted-error có diễn giải rõ ở mẫu hữu hạn. Policy chọn
threshold có coverage lớn nhất với one-sided upper bound không vượt target risk.
Nếu không khả thi, artifact ghi `feasible=false`.

### Có label leakage không?

Không theo inference path chuẩn: ground truth bị strip, incident ID/title được
làm opaque, policy selection chỉ đọc calibration labels. Test split chỉ áp dụng
policy đã freeze.

### LLM hallucination được chặn thế nào?

Node/evidence/SOP IDs phải có thật. GVL yêu cầu direct-root evidence cho
verification. Output malformed fail closed. Brief không được đổi verdict; nếu
brief LLM lỗi thì có deterministic fallback.

### Ticket history có quyết định RCA không?

Không. Ticket chỉ đóng góp historical prior. Root/fault phải được suy ra từ
telemetry và causal context hiện tại.

### Active acquisition có can thiệp mạng không?

Không. Provider chỉ đọc alarm, KPI và log. Query budget hữu hạn. Request không
thể hoàn thành được ghi `unavailable` và chuyển thành hướng dẫn kiểm tra thủ công.

### Case telco thật là gì?

Rogers outage ngày 8/7/2022, dựa trên nguồn CRTC và Rogers. Đây là retrospective
public evidence, không phải private replay. Claim phù hợp là provenance-backed
causal audit, không phải production deployment.

### Hạn chế lớn nhất?

Thiếu operator-private replay và prospective NOC study. Public metric traces
không có đầy đủ alarm/log/ticket context; distribution shift có thể làm policy
calibration không còn phù hợp.

## Artifact nên mở

- `artifacts/ewac-policy-calibration.json`
- artifact diagnostic triage policy tạo bởi `calibrate-diagnostic-triage`
- `artifacts/rcaeval-calibration.json`
- `artifacts/telco-case-study.rogers-2022.json`
- `artifacts/telco-case-study-validation.rogers-2022.json`
- report text/HTML của một incident

## Lệnh tái lập

```bash
python3 -m pytest -q
python3 -m telco_marco.cli run --scenario 8 --html /tmp/handoff.html
python3 -m telco_marco.cli calibrate-diagnostic-triage \
  --results /tmp/results.json --output /tmp/triage-policy.json
```
