| Configuration | Split | Global accuracy | Monocyte recall | MB sent | Wh |
|---|---|---|---|---|---|
| Centralized | Non-IID | 0.902 ± 0.004 | 0.79 | n/a | 0.35 |
| Local-only (mean of 4 models; Wh for all 4) | Non-IID | 0.674 ± 0.125 | 0.23 | n/a | 0.48 |
| FedAvg | Non-IID | 0.831 ± 0.004 | 0.01 | 46.5 | 0.67 |
| FedProx (μ = 0.01) | Non-IID | 0.835 ± 0.002 | 0.00 | 46.5 | 0.68 |
| FedAvg, float16 updates | Non-IID | 0.837 ± 0.004 | 0.02 | 35.0 | 0.66 |
| Centralized | IID | 0.904 ± 0.006 | 0.75 | n/a | 0.31 |
| Local-only (mean of 4 models; Wh for all 4) | IID | 0.840 ± 0.013 | 0.65 | n/a | 0.44 |
| FedAvg | IID | 0.873 ± 0.011 | 0.83 | 46.5 | 0.64 |
| FedProx (μ = 0.01) | IID | 0.883 ± 0.005 | 0.68 | 46.5 | 0.65 |
| FedAvg, float16 updates | IID | 0.878 ± 0.004 | 0.69 | 35.0 | 0.64 |
| FedAvg, DP ε = 8 | Non-IID | 0.781 ± 0.006 | 0.01 | 46.5 | 1.01 |
| FedAvg, DP ε = 4 | Non-IID | 0.763 ± 0.008 | 0.00 | 46.5 | 0.98 |
| FedAvg, DP ε = 2 | Non-IID | 0.741 ± 0.007 | 0.01 | 46.5 | 0.95 |
| FedAvg, DP ε = 1 | Non-IID | 0.654 ± 0.021 | 0.01 | 46.5 | 0.95 |

Mean ± standard deviation over seeds 0, 1, 2. Global accuracy and monocyte recall on the official BloodMNIST test set after 20 Rounds (or epochs). MB: Downlink + Uplink payload, all Hospitals, all Rounds. Wh: CPU (measured) + RAM (estimated) per run.
