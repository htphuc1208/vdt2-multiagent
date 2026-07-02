# TELCO-MARCO Method Card

## Mục tiêu

Trợ lý chẩn đoán cho NOC: gom telemetry, suy luận root cause, hỏi thêm dữ liệu khi thiếu, khuyến nghị SOP và bàn giao cho con người.

## Quy trình

`Evidence -> Diagnosis -> Grounded Arbitration -> Acquisition -> Report`

| Lớp | Artifact |
|---|---|
| Quan sát đa nguồn | TimeAlignedObservationProfile, TACG |
| Chẩn đoán có kiểm chứng | Hypothesis, GVL, EWAC-U |
| Thu thập chủ động | InformationRequest |
| Bàn giao NOC | SOP recommendations, Operator Handoff Brief |

Runtime không có giao diện thay đổi trạng thái mạng.

Mở tiếp: `incident_report.html`.
