# Dataset Placement Instructions

This repository does not redistribute the raw `TON_IoT Network` CSV file.

1. Download **`train_test_network.csv`** from the official UNSW Canberra Cyber Range Lab repository:
   - https://research.unsw.edu.au/projects/toniot-datasets
2. Place the file inside this directory as:
   - `data/train_test_network.csv`
3. Expected schema verified automatically by the notebook:
   - **211,043 rows × 44 columns** (42 predictive attributes + binary `label` + 10-class `type`).