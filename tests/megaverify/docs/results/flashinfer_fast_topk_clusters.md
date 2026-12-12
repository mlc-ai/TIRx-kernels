# flashinfer_fast_topk_clusters

Original: `tirx_kernels/ported/flashinfer/topk/fast_topk_clusters.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_fast_topk_clusters/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_fast_topk_clusters/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 8, slowest 17.3 s |

## Errors

### 1. nc=1 round reset of bank counter races prior reads

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `f32_all_equal_spill_nc1`):

```text
unordered read/write on shared#0[115140, 115144) in Task "row" item [0] of CTA 0: read by warp 21 lane 0 is not ordered before this write by warp 0 lane 0 (reads since: warp 30 lane 16 epoch 13, warp 30 lane 17 epoch 13, warp 30 lane 18 epoch 13, warp 30 lane 19 epoch 13) (strong: earlier None, this None; earlier epoch 23 seq 80, this epoch 25 seq 159, known epoch of earlier lane 21) [buffer v_5, warp 0 site 180 #1462]
```

The original (−) and the repair (+):

```diff
+ elif t > 1:
+     # Port: thread 0 resets the bank counter every thread read last round (plan.md).
+     txl.cuda.cta_sync()
```
