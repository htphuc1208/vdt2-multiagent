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
  --include-baselines direct_llm,cot_llm,react_single_agent,pc_causal \
  --output artifacts/operator-results.json

# Chấm prediction đã xuất từ một phương pháp/paper bên ngoài
python3 -m telco_marco.cli evaluate-dataset \
  --dataset data/operator-test.jsonl \
  --predictions artifacts/sota-method-predictions.jsonl \
  --output artifacts/paired-comparison.json

# Import all public RCAEval suites and export built-in proxy predictions.
python3 -m telco_marco.cli import-rcaeval \
  --source data/rcaeval \
  --systems RE1-OB,RE1-SS,RE1-TT,RE2-OB,RE2-SS,RE2-TT,RE3-OB,RE3-SS,RE3-TT \
  --output artifacts/rcaeval-all.jsonl \
  --baro-predictions artifacts/rcaeval-baselines/baro-public.jsonl \
  --baseline-output-dir artifacts/rcaeval-baselines

# Run the official RCAEval BARO implementation case-aligned with this benchmark.
PYTHONPATH=$PWD:/tmp/RCAEval /tmp/rcaeval-venv/bin/python \
  scripts/run_rcaeval_official.py \
  --rcaeval-source /tmp/RCAEval \
  --dataset-root data/rcaeval \
  --benchmark artifacts/rcaeval-all.jsonl \
  --split test \
  --methods baro \
  --workers 8 \
  --output-dir artifacts/rcaeval-official-baro

# Score official BARO plus stronger built-in baselines on the same held-out split.
python3 -m telco_marco.cli evaluate-dataset \
  --dataset artifacts/rcaeval-all.jsonl \
  --split test \
  --include-baselines multi_source_baro,pc_causal,rcd_or_pc,torai \
  --predictions artifacts/rcaeval-official-baro/rcaeval_baro.jsonl \
  --predictions artifacts/rcaeval-baselines/multi_source_baro_public.jsonl \
  --bootstrap-samples 1000 \
  --seed 7 \
  --output artifacts/rcaeval-official-baro-test-results.json

# Compare real LLM providers on the same bounded case list.
python3 -m telco_marco.cli evaluate-llm-matrix \
  --dataset artifacts/rcaeval-all.jsonl \
  --split test \
  --providers openai:gpt-4o-mini,deepseek:deepseek-v4-pro \
  --case-limit 30 \
  --pricing-file artifacts/llm-pricing.json \
  --output artifacts/llm-matrix.json
```

Prediction JSONL có dạng:

```json
{"case_id":"operator-A-001","method":"published_method_x",
 "root":"CELL-1","roots":["CELL-1"],"fault_class":"cell_outage",
 "accepted":true,"confidence":0.91,"latency_ms":120.0}
```

Mỗi method ngoài phải có đúng một prediction cho **mọi** case trong split được
chọn; runner từ chối file thiếu case hoặc trùng với tên baseline tích hợp.

## 5. Public RCAEval RE1/RE2/RE3 result

Repo có adapter import RCAEval (`import-rcaeval`), runner chấm điểm
(`evaluate-dataset`), Reliability-Calibrated Expert Arbiter
(`evaluate-calibrated-arbiter`) và LLM provider matrix
(`evaluate-llm-matrix`). Adapter hỗ trợ **RE1-OB**, **RE1-SS**, **RE1-TT**,
**RE2-OB**, **RE2-SS**, **RE2-TT**, **RE3-OB**, **RE3-SS** và **RE3-TT**. RE1
là metric-only; RE2/RE3 đọc thêm fixture `metrics.json`, `logs.csv` và
`traces.csv` khi có, đồng thời hỗ trợ layout Zenodo thật với
`simple_metrics.csv`, `data.csv`, `logts.csv`, `tracets_err.csv`,
`tracets_lat.csv`, `logs.csv`, `traces.csv` và `inject_time.txt`.

Split mặc định: RE1 repeat 1–2 calibration, repeat 3–5 held-out test; RE2
instance 1 calibration, instance 2–3 held-out test; RE3 hash-stratified
calibration/test. Import hiện tại tạo **735 case**: 267 calibration và
**468 held-out test**.

`evaluate-dataset --include-baselines` hỗ trợ các baseline tích hợp:
`single_agent`, `single_agent_rag`, `flat_majority_vote`, `oracle_signature`,
`multi_source_baro`, `pc_causal`, `rcd_or_pc`, `torai`, `direct_llm`,
`cot_llm`, `react_single_agent`. Các published SOTA không có runner sạch phải
được nạp bằng prediction JSONL case-aligned qua `--predictions`; không copy số
từ paper khác vào artifact.

`evaluate-llm-matrix` ghi per-provider root/fault/root+fault accuracy,
automation coverage, unsafe auto, latency, prompt/completion tokens, estimated
cost per incident, GVL rejection rate và guardrail rejection rate. Artifact thật
hiện tại là `artifacts/llm-matrix.json`, status `complete`, 30 case/provider,
không có case error. Scope của artifact là
`diagnosis_gvl_single_iteration_no_debate_action_brief`, tức đo RCA/grounding
với backend thật nhưng chưa đo full debate/action-LLM/operator-brief runtime.
Kết quả hiện tại: `openai:gpt-4o-mini` đạt 96.7% root / 76.7% fault / 73.3%
root+fault, cost/incident $0.001736, GVL rejection 29.9%; `deepseek:deepseek-v4-pro`
đạt 90.0% / 70.0% / 66.7%, cost/incident $0.004526, GVL rejection 8.3%.
File `examples/llm-pricing.template.json` chỉ mô tả shape; các giá trị 0 phải
được thay bằng pricing thật, nếu không CLI sẽ từ chối.

Official BARO được chạy bằng RCAEval commit `5e96b70`, tạo 468/468 prediction
và 0 failure. Official PC/CIRCA graph heads đã smoke-test được, nhưng full run
gặp FisherZ singular matrix và long-running high-dimensional Train Ticket cases;
vì vậy chúng chỉ được ghi là attempted trong ledger, không đưa vào bảng chính
như reproduced SOTA.

Artifact chính: `artifacts/rcaeval-official-baro-test-results.json`.
Dataset SHA-256: `43ae7f20373cf962d3e5756b20178caeaf8791f41a1b0b5b10ced9826877b4d2`.

| Method | N | Root Acc | Fault Acc | Root+Fault Acc | Coverage | Accepted precision | Unsafe auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official RCAEval BARO | 468 | 49.8% | 40.2% | 27.1% | 100.0% | 49.8% | 50.2% |
| Multi-source BARO proxy | 468 | 69.7% | 45.1% | 35.3% | 100.0% | 69.7% | 30.3% |
| PC-causal | 468 | 71.2% | 44.0% | 37.0% | 100.0% | 71.2% | 28.8% |
| RCD-or-PC proxy | 468 | 71.2% | 44.0% | 37.0% | 100.0% | 71.2% | 28.8% |
| TORAI proxy | 468 | 69.7% | 45.1% | 35.3% | 100.0% | 69.7% | 30.3% |
| **TELCO-MARCO** | 468 | 60.5% | 40.6% | 30.6% | 3.6% | 76.5% | 0.9% |

So với official BARO, TELCO-MARCO tăng root accuracy **+10.7 điểm %** với paired
bootstrap CI `[4.5, 16.7]` và exact McNemar `p=7.27e-4`. Fault accuracy chỉ tăng
0.4 điểm % và CI cắt 0; không claim cải thiện fault classification. So với
PC-causal, TELCO-MARCO thấp hơn **10.7 điểm %** về root accuracy, nên claim
đúng là selective safety: chỉ auto-accept 17/468 case, 4 unsafe, tức unsafe
auto trên toàn split là 0.9%.

Breakdown theo suite:

| Suite | Method | N | Root | Fault | Root+Fault | Coverage | Unsafe |
|---|---|---:|---:|---:|---:|---:|---:|
| RE1 | Official BARO | 225 | 73.3% | 57.3% | 42.2% | 100.0% | 26.7% |
| RE1 | PC-causal | 225 | 83.1% | 54.2% | 48.9% | 100.0% | 16.9% |
| RE1 | TELCO-MARCO | 225 | 61.8% | 48.9% | 36.0% | 0.0% | 0.0% |
| RE2 | Official BARO | 180 | 29.4% | 32.8% | 17.8% | 100.0% | 70.6% |
| RE2 | PC-causal | 180 | 61.1% | 46.7% | 35.0% | 100.0% | 38.9% |
| RE2 | TELCO-MARCO | 180 | 59.4% | 44.4% | 34.4% | 9.4% | 2.2% |
| RE3 | Official BARO | 63 | 23.8% | 0.0% | 0.0% | 100.0% | 76.2% |
| RE3 | PC-causal | 63 | 57.1% | 0.0% | 0.0% | 100.0% | 42.9% |
| RE3 | TELCO-MARCO | 63 | 58.7% | 0.0% | 0.0% | 0.0% | 0.0% |

RE3 dùng nhãn code-level `f1`--`f5`; các baseline hiện chưa map được fault
class code-level, vì vậy cột Fault/Root+Fault ở RE3 bằng 0 dù root localization
vẫn được chấm.

## 6. Public telco case-study artifact

Case study telco thật không được commit dữ liệu thô. Public artifact phải chứa
timeline/topology/telemetry đã ẩn danh, verdict, evidence refs, SOP/HITL outcome
và bounded metrics. Repo có validator:

```bash
python3 -m telco_marco.cli validate-case-study \
  --case-study examples/telco_case_study.redacted.example.json \
  --output artifacts/telco-case-study-validation.example.json

# Audit paper-facing RCAEval numbers against JSON artifacts.
python3 scripts/audit_paper_artifacts.py
```

Validator kiểm tra `redaction.anonymous=true`, `raw_data_committed=false`, refs
không treo, telemetry đã đánh dấu redacted, root top-1 nằm trong top-3, outcome
tồn tại và không có dấu hiệu public leak phổ biến như email, IPv4, chuỗi số dài
hoặc từ nhạy cảm thường gặp. Artifact blocker hiện tại là
`artifacts/telco-case-study.pending.json`. Ví dụ trong `examples/` chỉ là schema
minh họa, không được dùng làm incident thật.

## 7. Điều kiện để tuyên bố vượt một phương pháp

Không dùng một point estimate đơn lẻ. Claim hiện tại được giới hạn là
**selective-safety trade-off trên RCAEval RE1/RE2/RE3 held-out split và
root-accuracy gain so với official BARO**, chưa phải vượt toàn bộ SOTA.
Một claim mạnh cần đồng thời:

1. cùng test split, cùng input telemetry và cùng policy label;
2. chênh lệch accuracy có paired confidence interval không cắt 0;
3. exact McNemar `p < 0.05`;
4. unsafe acceptance không cao hơn baseline;
5. kết quả lặp lại trên public/operator dataset độc lập nếu muốn claim rộng hơn.

## 8. Cảnh báo về tính khả giải của benchmark nội bộ

Generator synthetic gán cho mỗi fault class một root signature duy nhất. Do đó
một baseline `oracle_signature` (đối chiếu đúng signature) đạt 100% trên các tier
clean/hard/missing-root — bằng đúng TELCO-MARCO. Con số 100% vì vậy chứng minh
tính nhất quán trên simulator, **không** chứng minh vượt trội so với baseline
mạnh. Đóng góp bảo vệ được bằng thực nghiệm là **selective safety**: 0% unsafe
acceptance với coverage có chặn rủi ro thống kê (xem `docs/METHOD.md` §13), chứ
không phải headline accuracy.
