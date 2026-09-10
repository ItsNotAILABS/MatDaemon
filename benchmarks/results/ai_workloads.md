# MatDaemon AI workload benchmarks

| Workload | Median | GFLOPS | % of roofline | GB/s | Arith. intensity | Residual (rel) |
|---|---|---:|---:|---:|---:|---:|
| attention_block_seq512 | 0.0326s | 66.4 | 41.7 | 2.6 | 25.8 | 1.88e-07
| attention_block_seq1024 | 0.1683s | 51.4 | 32.3 | 1.8 | 28.7 | 1.85e-07
| attention_block_seq2048 | 0.5396s | 64.2 | 40.3 | 2.1 | 30.4 | 2.73e-07
| qk_scores_seq1024 | 0.0971s | 88.5 | 55.6 | 1.7 | 51.2 | n/a |
| qk_scores_seq2048 | 0.3429s | 100.2 | 62.9 | 1.8 | 56.9 | n/a |
| qk_scores_seq4096 | 2.0170s | 68.1 | 42.8 | 1.1 | 60.2 | n/a |
| ffn_block_7b | 3.8012s | 144.7 | 90.9 | 0.3 | 482.0 | 1.68e-07
| moe_block_top1 | 0.0916s | 94.0 | 59.0 | 1.8 | 52.6 | n/a |
| rag_top10_50k | 0.0043s | 17.9 | 92.8 | 35.8 | 0.5 | n/a |

Methodology: see `matdaemon/bench.py` (warmup, min/median/p90, 2*M*N*K FLOP counting, bytes-moved accounting, roofline vs calibrated machine peak, float64 residuals).
