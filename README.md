# DLC Assignment 2 — Operation Night Shift

## Folder structure
- `data/`: phiusiil.csv, Event_traces.csv, anomaly_label.csv, HDFS.log_templates.csv
- `models/`: cnn.pt, cnn_meta.pt, rnn.pt, rnn_meta.pt, tfidf_baseline.joblib, count_threshold.npy
- `outputs/`: redteam_urls.csv, redteam_scored_predict.csv, test_blocks_20_scored_predict.csv, hdfs_splits.pkl
- `predict.py`: unified predictor for `url` or `events`/`Features` CSV columns

## Run order
1. `part1_phishing.ipynb` (cells 0 -> 1.4)
2. `part2_logs.ipynb` (cells 0 -> 2.4)
3. `part3_handover.ipynb` (cells 3.0 -> 3.2)

## predict.py usage
```bash
python predict.py --input input.csv --output out.csv
Input CSV must contain column url (URLs) or events/Features (HDFS sequences).
Outputs same rows with score (0-1) and alert (0/1).