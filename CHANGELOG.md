# Changelog

All notable changes to `weather-residual-attention-lstm` are documented here.

## [0.1.0] - 2026-12-23 (P3-A Pre-Release Staging)
- Completed bilingual (Chinese/English) `README.md` with Mermaid architecture diagram and verified CLI reference (`train_weather_lstm.py --help`).
- Verified and documented all 5 model metrics directly recomputed from historical `test_predictions.csv` (n = 7,869), explicitly highlighting the `NaiveLastValueBaseline` comparison (`MSE -23.22%`, `MAE -10.80%`).
- Sanitized local path in `results/metrics_summary.json` and excluded raw `weather.csv`, course `.docx/.pdf` reports, and large per-sample prediction CSV.
- Documented `clean_splits()` bidirectional interpolation caveat and dataset provenance.
- `LICENSE` intentionally withheld pending author confirmation.
