# RX34 result card

Status: **complete**. GPU NVIDIA A100-SXM4-80GB, output cap 4,096, 720 of 720 calls, 256 of 256 whole blocks, 36 sources.

Correct at 1,536 tokens: B0 115 of 256, BL 94 of 208, BF 149 of 256.

| Test | Blocks | Ahead | Behind | Ties | Sign-test p | Holm p | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| BF finishes sooner than B0 | 256 | 121 | 54 | 81 | <0.0001 | <0.0001 | replicated on these tasks |
| BF correct vs B0 | 256 | 52 | 18 | 186 | <0.0001 | 0.0001 | replicated on these tasks |
| BF correct vs BL | 208 | 40 | 13 | 155 | 0.0003 | 0.0003 | replicated on these tasks |

Exact two-sided sign tests over matched blocks, read at 1,536 output tokens, Holm step-down at 0.05 over the three tests; fixed in rx_plan.json before any RX34 call.
