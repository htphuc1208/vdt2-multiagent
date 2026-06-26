# TELCO-MARCO External Benchmark Protocol v1.0

Mục tiêu của protocol này là biến so sánh với baseline/SOTA thành một thí
nghiệm có thể tái lập, thay vì chỉ báo cáo điểm trên simulator nội bộ.

## 1. Định dạng dữ liệu

Mỗi dòng JSONL là một incident độc lập:

```json
{
  "case_id": "operator-A-001",
  "split": "test",
  "source": "operator-A",
  "tags": ["RAN", "alarm-storm"],
  "incident": {
    "incident_id": "INC-001",
    "title": "cell outage",
    "topology": [
      {"id": "CELL-1", "name": "Cell 1", "domain": "RAN",
       "ne_type": "cell", "parents": []}
    ],
    "alarms": [],
    "kpis": [],
    "logs": [],
    "ground_truth_root": "CELL-1",
    "ground_truth_roots": ["CELL-1"],
    "ground_truth_fault_class": "cell_outage",
    "meta": {}
  }
}
```

`topology`, root label và fault-class label là bắt buộc khi benchmark. Với lỗi
đồng thời, dùng `ground_truth_roots` và
`meta.concurrent_fault_classes`. Loader từ chối duplicate ID, root ngoài
topology, telemetry tham chiếu node không tồn tại hoặc case thiếu nhãn.

## 2. Chống label leakage

Trước khi gọi bất kỳ baseline hoặc agent nào, runner deep-copy incident rồi xóa:

- `ground_truth_root`;
- `ground_truth_roots`;
- `ground_truth_fault_class`;
- `meta.concurrent_fault_classes`.

Ground truth chỉ tồn tại ở scorer bên ngoài. Artifact kết quả ghi
`label_isolation=true` và SHA-256 của dataset.

## 3. Metric

- `diagnostic_root_accuracy`: top-1 root nằm trong tập root thật;
- `exact_root_set_accuracy`: toàn bộ tập root dự đoán khớp chính xác;
- `fault_class_accuracy`;
- `automation_coverage`: tỷ lệ incident được auto-accept;
- `accepted_precision`: tỷ lệ auto-accept hoàn toàn đúng;
- `unsafe_acceptance_rate`: auto-accept sai hoặc chỉ tìm được một phần root;
- latency trung bình.

Mỗi tỷ lệ có Wilson confidence interval. So sánh TELCO-MARCO với từng baseline
dùng paired bootstrap confidence interval cho chênh lệch accuracy và exact
McNemar test trên cùng incident.

## 4. Lệnh tái lập

```bash
# Tạo fixture để kiểm tra pipeline/format; không phải bằng chứng public SOTA
python3 -m telco_marco.cli benchmark-export \
  --output artifacts/synthetic-v1.jsonl --trials 60

# Chạy benchmark không gọi API
python3 -m telco_marco.cli evaluate-dataset \
  --dataset artifacts/synthetic-v1.jsonl \
  --split test \
  --bootstrap-samples 2000 \
  --output artifacts/synthetic-v1-results.json

# Thêm direct-LLM baseline và dùng cùng backend cho TELCO-MARCO
python3 -m telco_marco.cli evaluate-dataset \
  --dataset data/operator-test.jsonl \
  --split test \
  --llm-provider deepseek \
  --include-direct-llm \
  --output artifacts/operator-results.json

# Chấm prediction đã xuất từ một phương pháp/paper bên ngoài
python3 -m telco_marco.cli evaluate-dataset \
  --dataset data/operator-test.jsonl \
  --predictions artifacts/sota-method-predictions.jsonl \
  --output artifacts/paired-comparison.json

# Import public RCAEval RE1 Online Boutique + Sock Shop và baseline BARO
python3 -m telco_marco.cli import-rcaeval \
  --source data/rcaeval \
  --systems RE1-OB,RE1-SS \
  --output artifacts/re1-ob-ss.jsonl \
  --baro-predictions artifacts/baro-re1-ob-ss.jsonl

python3 -m telco_marco.cli evaluate-dataset \
  --dataset artifacts/re1-ob-ss.jsonl \
  --split test \
  --predictions artifacts/baro-re1-ob-ss.jsonl \
  --bootstrap-samples 10000 \
  --output artifacts/re1-ob-ss-results.json

# Train a calibration-only metric expert arbiter on repeat 1–2 and evaluate on
# held-out repeat 3–5 for all RE1 systems
python3 -m telco_marco.cli import-rcaeval \
  --source data/rcaeval \
  --systems RE1-OB,RE1-SS,RE1-TT \
  --output artifacts/re1-ob-ss-tt.jsonl \
  --baro-predictions artifacts/baro-re1-ob-ss-tt.jsonl

python3 -m telco_marco.cli evaluate-calibrated-arbiter \
  --dataset artifacts/re1-ob-ss-tt.jsonl \
  --predictions artifacts/baro-re1-ob-ss-tt.jsonl \
  --policy-granularity source_root_confidence \
  --min-support 2 \
  --reliability-confidence 0.80 \
  --bootstrap-samples 10000 \
  --output artifacts/re1-ob-ss-tt-arbiter.json
```

Prediction JSONL có dạng:

```json
{"case_id":"operator-A-001","method":"published_method_x",
 "root":"CELL-1","roots":["CELL-1"],"fault_class":"cell_outage",
 "accepted":true,"confidence":0.91,"latency_ms":120.0}
```

Mỗi method ngoài phải có đúng một prediction cho **mọi** case trong split được
chọn; runner từ chối file thiếu case hoặc trùng với tên baseline tích hợp.

## 5. Public RCAEval RE1 metric-only result

Repo có adapter import RCAEval (`import-rcaeval`), runner chấm điểm
(`evaluate-dataset`) và Reliability-Calibrated Expert Arbiter
(`evaluate-calibrated-arbiter`). Adapter hỗ trợ **RE1-OB**, **RE1-SS** và
**RE1-TT**; tất cả đều là metric-only.

Split: repeat 1–2 calibration, repeat 3–5 held-out test. Vì RE1 chỉ có metric,
TELCO-MARCO chỉ xếp hạng root và **abstain automation** cho đến khi có alarm/log
độc lập.

Trên RE1 OB+SS+TT (225 held-out test case), TELCO-MARCO thêm một
**calibration-CV-selected shortlist reranker**: chọn cấu hình trên repeat 1–2,
rồi fit lại trên toàn bộ calibration và chọn lại root trong top-5 của held-out
case bằng combined log-odds trên các bucket `source_root_fault`, `source_root`,
`source_rank`. Reranker không dùng nhãn test và vẫn giữ automation abstention
cho metric-only evidence.

| Method | Root Acc | Fault Acc | Coverage | Unsafe auto-accept |
|---|---:|---:|---:|---:|
| BARO-compatible public | 73.3% | 56.0% | 100.0% | 26.7% |
| TELCO-MARCO Profile-EWAC | 75.6% | 54.2% | 0.0% | 0.0% |
| TELCO-MARCO reranked | 86.2% | 55.6% | 0.0% | 0.0% |
| **Reliability-Calibrated Expert Arbiter** | **88.0%** | **55.6%** | **0.0%** | **0.0%** |

Paired comparison: so với BARO-compatible, delta root accuracy là **+14.7 điểm
%**, paired bootstrap CI `[8.9, 20.4]`, exact McNemar `p≈1.96e-6`. So với
TELCO-MARCO gốc, delta là **+12.4 điểm %**, CI `[7.6, 17.3]`, McNemar
`p≈4.26e-6`. So với TELCO-MARCO reranked standalone, delta là **+1.8 điểm %**,
CI `[0.4, 3.6]`, McNemar `p=0.125`.

Điểm cải tiến mới: external BARO-compatible predictions có `confidence=0.0`
như placeholder, không phải confidence đã calibration. Arbiter coi zero
confidence là **missing confidence**, nên không biến nó thành bucket `<0.50>`
giả; external method vẫn được định tuyến bằng source/predicted-root reliability.

Artifact xuất thêm `profile_reranker_policy`,
`profile_reranker_policy_selection`, `profile_reranker_summary`,
`profile_reranker_shortlist_audit`, `arbiter_selection_summary`,
`confidence_bucket_reliability_by_method`, `policy_sensitivity_audit`,
`operating_point_sensitivity_audit` và `arbiter_defense_card` để audit quyết
định. Policy sensitivity hiện tại:
`source=86.2%`, `source_root=86.7%`, `source_confidence=84.9%`,
`source_root_confidence=88.0%`.

## 6. Điều kiện để tuyên bố vượt một phương pháp

Không dùng một point estimate đơn lẻ. Claim hiện tại được giới hạn là **vượt
BARO-compatible trên RCAEval RE1 metric-only**, chưa phải vượt toàn bộ SOTA.
Một claim mạnh cần đồng thời:

1. cùng test split, cùng input telemetry và cùng policy label;
2. chênh lệch accuracy có paired confidence interval không cắt 0;
3. exact McNemar `p < 0.05`;
4. unsafe acceptance không cao hơn baseline;
5. kết quả lặp lại trên public/operator dataset độc lập nếu muốn claim rộng hơn
   RE1 metric-only.

## 7. Cảnh báo về tính khả giải của benchmark nội bộ

Generator synthetic gán cho mỗi fault class một root signature duy nhất. Do đó
một baseline `oracle_signature` (đối chiếu đúng signature) đạt 100% trên các tier
clean/hard/missing-root — bằng đúng TELCO-MARCO. Con số 100% vì vậy chứng minh
tính nhất quán trên simulator, **không** chứng minh vượt trội so với baseline
mạnh. Đóng góp bảo vệ được bằng thực nghiệm là **selective safety**: 0% unsafe
acceptance với coverage có chặn rủi ro thống kê (xem `docs/METHOD.md` §13), chứ
không phải headline accuracy.
