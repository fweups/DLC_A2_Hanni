# DLC Assignment 2 — Operation Night Shift

**Team:** Hanni  
**Member:** Yerkenaz Bazarbayeva (Student ID 241389, Group CS-2428)

## Overview
Two detectors for a Security Operations Centre (SOC):
1. Character-level CNN for phishing URL classification (PhiUSIIL).
2. LSTM with `pack_padded_sequence` for anomalous HDFS block sequences.

## Repository structure
```text
DLC_A2_Hanni/
├── DLC_A2_Hanni_report.pdf
├── part1_phishing.ipynb          # executed with outputs
├── part2_logs.ipynb              # executed with outputs
├── part3_handover.ipynb          # executed with outputs
├── predict.py                    # unified predictor (URL or events CSV)
├── requirements.txt              # pinned versions
├── README.md
├── models/
│   ├── cnn.pt                    # trained CharCNN weights
│   ├── cnn_meta.pt               # char2idx, L, threshold, vocab_size
│   ├── rnn.pt                    # trained LogLSTM weights
│   ├── rnn_meta.pt               # ev2idx, L, threshold, vocab_size
│   ├── tfidf_baseline.joblib     # TF-IDF raw + normalised baselines
│   └── count_threshold.npy       # count-baseline threshold
└── outputs/
    ├── redteam_urls.csv
    ├── redteam_scored_predict.csv
    └── test_blocks_20_scored_predict.csv 
```
Datasets are not included. Place them in a data/ folder before running.

## Datasets
1. PhiUSIIL Phishing URL Dataset (UCI ID 967) → data/phiusiil.csv
  - Keep columns URL, Domain, label with label inverted so 1 = phishing.
2. Loghub HDFS_v1 (preprocessed/) → data/Event_traces.csv, data/anomaly_label.csv, data/HDFS.log_templates.csv

## Environment
Python 3.10+, PyTorch, scikit-learn, pandas, matplotlib. Tested on Google Colab with T4 GPU.
Install dependencies:
```bash
pip install -r requirements.txt
```
## Run order
1. part1_phishing.ipynb
  - Cell 0: mount Drive / set BASE
  - Cells 1.1 → 1.4: exploration, domain split + TF-IDF, CharCNN, red team
  - Saves: models/cnn.pt, models/cnn_meta.pt, models/tfidf_baseline.joblib, outputs/redteam_urls.csv
2. part2_logs.ipynb
  - Cell 0 + 2.1: 150,000-block stratified sample, 70/15/15 split, seen/unseen
  - Cells 2.2 → 2.4: count baseline, LSTM with packing, order test, 3 explained blocks
  - Saves: models/rnn.pt, models/rnn_meta.pt, models/count_threshold.npy
3. part3_handover.ipynb
  - Writes predict.py, runs it on red-team URLs and 20 test blocks
  - Saves: outputs/redteam_scored_predict.csv, outputs/test_blocks_20_scored_predict.csv

### predict.py usage
```bash
python predict.py \
  --input  path/to/input.csv \
  --output path/to/output.csv \
  --model_dir path/to/models
```
  - Input CSV must contain a column named url or events / Features.
  - Default --model_dir is /content/drive/MyDrive/DLC_A2/models.
  - Output: same rows plus score (0–1) and alert (0/1), using the saved validation threshold.
  - URL model threshold: 0.2397; HDFS model threshold: 0.9790.

## Reproducibility
  - Random seed 42 fixed for NumPy and PyTorch.
  - Vocabulary and TF-IDF fitted on training split only.
  - Thresholds chosen on validation (max F1), applied once to test.
  - No URLs were opened, resolved, or registered.

## Key results
| Detector | Test PR-AUC | Test F1 | Test FPR |
|---|---:|---:|---:|
| CharCNN (URLs) | 0.9993 | 0.9982 | 0.0002 |
| TF-IDF + LR (URLs) | 0.9995 | 0.9979 | 0.0006 |
| Count + LR (HDFS) | 0.9602 | 0.9732 | 0.0014 |
| LSTM (HDFS) | 0.9849 | 0.9762 | 0.0001 |

Unseen-sequence HDFS test: LSTM PR-AUC 0.9559. Order test: shuffled PR-AUC 0.0594.
