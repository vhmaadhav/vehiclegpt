# MiniCPM5-1B LoRA SFT Evaluation Summary (Unconstrained Greedy Decode)

| split | checkpoint | n | call_exact | tool_acc | verifier_pass | silent_wrong |
|---|---|---:|---:|---:|---:|---:|
| dev | base | 300 | 0.1433 | 0.1633 | 0.3800 | 0.3533 |
| dev | ep1 | 300 | 0.9933 | 1.0000 | 0.7933 | 0.0067 |
| dev | ep2 | 300 | 0.9967 | 1.0000 | 0.8433 | 0.0033 |
| robust | base | 466 | 0.1481 | 0.1545 | 0.2339 | 0.2253 |
| robust | ep2 | 466 | 1.0000 | 1.0000 | 0.8090 | 0.0000 |

Zero 8-gram overlap with held-out (200 Qs) and robust eval (476 variants): see `overlap_report.json`.
