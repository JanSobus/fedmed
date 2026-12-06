| Configuration | Split | Global accuracy | Monocyte recall | MB sent | Wh |
|---|---|---|---|---|---|
| Centralized | Non-IID | 0.909 ± 0.004 | 0.82 | n/a | 0.34 |
| Local-only (4 Hospitals' own models; Wh for all 4) | Non-IID | 0.674 ± 0.112 | 0.23 | n/a | 0.47 |
| FedAvg | Non-IID | 0.837 ± 0.009 | 0.03 | 46.5 | 0.67 |
| FedProx (μ = 0.01) | Non-IID | 0.834 ± 0.004 | 0.01 | 46.5 | 0.68 |
| FedAvg, float16 updates | Non-IID | 0.840 ± 0.012 | 0.05 | 35.0 | 0.67 |
| Centralized | IID | 0.901 ± 0.001 | 0.84 | n/a | 0.31 |
| Local-only (4 Hospitals' own models; Wh for all 4) | IID | 0.836 ± 0.018 | 0.60 | n/a | 0.44 |
| FedAvg | IID | 0.875 ± 0.005 | 0.60 | 46.5 | 0.65 |
| FedProx (μ = 0.01) | IID | 0.871 ± 0.005 | 0.57 | 46.5 | 0.65 |
| FedAvg, float16 updates | IID | 0.875 ± 0.009 | 0.55 | 35.0 | 0.64 |
| FedAvg, DP ε = 8 | Non-IID | 0.774 ± 0.006 | 0.01 | 46.5 | 1.00 |
| FedAvg, DP ε = 4 | Non-IID | 0.758 ± 0.006 | 0.01 | 46.5 | 0.98 |
| FedAvg, DP ε = 2 | Non-IID | 0.735 ± 0.010 | 0.01 | 46.5 | 0.96 |
| FedAvg, DP ε = 1 | Non-IID | 0.653 ± 0.013 | 0.02 | 46.5 | 0.95 |

Mean ± standard deviation over seeds 0, 1, 2; for Local-only, over all its models (every Hospital, every seed). Global accuracy and monocyte recall on the official BloodMNIST test set after 20 Rounds (or epochs). MB: Downlink + Uplink payload, all Hospitals, all Rounds. Wh: CPU (measured) + RAM (estimated) per run.
