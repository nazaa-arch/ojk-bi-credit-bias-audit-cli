# AI Credit-Scoring & Bias Audit CLI (OJK/BI Ready)

[![CI](https://github.com/nazaa-arch/ojk-bi-credit-bias-audit-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/ojk-bi-credit-bias-audit-cli/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

CLI Python **zero-dependency** untuk mengaudit model credit scoring tabular terhadap keadilan demografis (*fairness*), bias algoritmik, dan keterjelasan (*explainability*) sebagai persiapan kepatuhan tata kelola AI di sektor keuangan (OJK/BI).

## Fitur Utama / Key Features
- **Approval Rate per Kelompok Demografis**: Menghitung tingkat persetujuan kredit untuk tiap segmen (mis. wilayah, gender, kelompok usia).
- **Disparate Impact Ratio (4/5ths Rule)**: Mendeteksi pelanggaran ambang batas rasio `< 0.80` terhadap kelompok referensi.
- **Demographic Parity Difference & Equal Opportunity Difference**: Mengukur selisih tingkat persetujuan dan True Positive Rate (TPR) pada debitur yang layak.
- **Feature-Attribution Summary**: Ringkasan korelasi fitur numerik terhadap keputusan persetujuan untuk keterjelasan audit.
- **OJK/BI Audit Readiness Report**: Ekspor laporan siap review dalam format **Markdown** atau **JSON**.

## Penggunaan / Usage
```bash
python -m credit_bias_audit.cli \
  --input sample_data/credit_predictions.csv \
  --group-col region \
  --pred-col predicted_approved \
  --label-col actual_repaid \
  --format markdown
```

Untuk ekspor JSON:
```bash
python -m credit_bias_audit.cli \
  --input sample_data/credit_predictions.csv \
  --group-col region \
  --pred-col predicted_approved \
  --label-col actual_repaid \
  --format json \
  --output audit_report.json
```

## Menjalankan Pengujian / Running Tests
```bash
python -m unittest discover -s tests -v
```

## License
MIT License - Copyright (c) 2026 Muhammad Naza Firmansyah
