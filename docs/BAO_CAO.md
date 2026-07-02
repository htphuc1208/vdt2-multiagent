# Báo cáo TELCO-MARCO

## 1. Bài toán

TELCO-MARCO là trợ lý chẩn đoán sự cố cho kỹ sư NOC. Hệ thống đọc alarm, KPI,
log và topology; đưa ra giả thuyết nguyên nhân gốc; chủ động hỏi thêm telemetry;
truy hồi SOP đã phê duyệt; sau đó bàn giao báo cáo cho con người. Runtime không
có giao diện thay đổi trạng thái mạng.

## 2. Quy trình

`Evidence -> Diagnosis -> Grounded Arbitration -> Acquisition -> Report`

- **Evidence:** chuẩn hóa telemetry thành evidence có ID và time-aligned profile.
- **Diagnosis:** LLM đề xuất root/fault dưới dạng JSON, chỉ dùng node/evidence có thật.
- **Grounded Arbitration:** prosecutor, defender, critic, GVL và EWAC-U phản biện.
- **Acquisition:** nếu chưa đủ chắc chắn, sinh `InformationRequest`, gọi API
  telemetry chỉ đọc và chẩn đoán lại trong query budget.
- **Report:** sinh `Operator Handoff Brief` cho NOC.

## 3. Hai trạng thái bàn giao

### Conclusive triage

Báo cáo nêu root/fault, confidence, evidence refs, caveat và SOP hiện hành được
khuyến nghị để kỹ sư NOC xem xét.

### Inconclusive

Báo cáo nêu shortlist, telemetry còn thiếu hoặc không lấy được, cùng hành động
thủ công: kiểm tra nguồn vật lý, thu log tại thiết bị, cử kỹ sư hiện trường hoặc
escalate domain owner.

Brief luôn tồn tại. Nếu LLM viết brief lỗi, hệ thống tạo bản deterministic.

## 4. GVL dựa trên LLM có ràng buộc

LLM đánh giá direct-root support, fault support, propagation, temporal
consistency, uncertainty và missing evidence. Code kiểm tra schema, node ID,
evidence ID và miền `[0,1]`. Không được `verified=true` nếu không cite telemetry
trực tiếp trên root. Output lỗi thì fail closed.

GVL không đọc ground truth và không tra bảng fault signature.

## 5. EWAC-U và hiệu chuẩn

EWAC-U là họ hàm điểm tuyến tính có thể giải thích, không phải xác suất đã
calibrate và không có claim tối ưu toàn cục. Trọng số hỗ trợ và penalty chịu
ràng buộc dấu; các hard gate không được học để bỏ qua.

`DiagnosticTriagePolicy` quét threshold trên calibration split. Mỗi threshold
được kiểm tra bằng cận trên lỗi một phía Clopper-Pearson. Policy chọn coverage
lớn nhất thỏa `risk_upper_bound <= target_risk`; tie-break theo empirical risk
và threshold. Policy infeasible, malformed hoặc sai dataset hash đều tạo
`inconclusive`.

## 6. RAG SOP và lịch sử ticket

RAG kết hợp FTS5/BM25, embedding tùy chọn, cosine, reciprocal-rank fusion và
metadata boost. Chỉ SOP `approved` còn hiệu lực và ticket `resolved` được dùng.
Fault class chỉ là boost. Ticket history chỉ tạo prior, không quyết định RCA.

Identifier nhạy cảm được redact trước embedding; raw ticket comments không ra
ngoài. Khi API/index lỗi, hệ thống fallback BM25 và ghi audit degraded mode.

## 7. Metrics

- root accuracy, fault accuracy, root+fault accuracy;
- exact root-set accuracy;
- conclusive-triage coverage, precision và error rate;
- inconclusive rate;
- request/fulfilled/unavailable rate của active acquisition;
- latency.

Calibration chỉ dùng split calibration; split test chỉ dùng để report policy đã
freeze.

## 8. Dữ liệu và case study

- Synthetic scenarios kiểm thử dropped telemetry, duplicate storm, clock skew,
  distractor và multi-root.
- RCAEval cung cấp public metric-only traces theo protocol label-isolated.
- Case Rogers Canada ngày 8/7/2022 là retrospective public real incident có
  provenance CRTC/Rogers. Root công khai liên quan thay đổi cấu hình distribution
  routers trong IP core, bỏ policy filter và làm flood routing information.

Case Rogers không phải operator-private telemetry replay và không chứng minh
triển khai NOC thực tế.

## 9. Kết luận

Đóng góp chính là biến RCA thành quy trình trợ lý có bằng chứng, abstention hữu
ích, thu thập telemetry chủ động và operating point được hiệu chuẩn thống kê.
Con người là điểm kết thúc của quy trình vận hành.
