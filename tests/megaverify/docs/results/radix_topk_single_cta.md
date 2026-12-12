# radix_topk_single_cta

Original: `tirx_kernels/ported/flashinfer/topk/radix_topk_single_cta.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/radix_topk_single_cta/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/radix_topk_single_cta/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 11, slowest 0.6 s |

## Errors

### 1. no CTA barrier after nondet tie collection; next row overwrites s_ordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `basic_nondet`):

```text
the give of v[0:128], v_2[4:5], out_idx[0:16], out_val[0:16] in Task "emit_ties" item [0] of CTA 0 does not happen after the write of global#2[0, 4) by warp 2 lane 0: give releases an access not ordered before it (givers: warp 2 lane 0, warp 2 lane 1, warp 2 lane 2, warp 2 lane 3, warp 2 lane 4, warp 2 lane 5, warp 2 lane 6, warp 2 lane 7, warp 2 lane 8, warp 2 lane 9, warp 2 lane 10, warp 2 lane 11, warp 2 lane 12, warp 2 lane 13, warp 2 lane 14, warp 2 lane 15, warp 2 lane 16, warp 2 lane 17, warp 2 lane 18, warp 2 lane 19, warp 2 lane 20, warp 2 lane 21, warp 2 lane 22, warp 2 lane 23, warp …
```

The original (−) and the repair (+):

```diff
- # slower threads may still read here.
- mk.give(launcher, item, owns=owned)
+ # slower threads may still read here.
+ bar_sync()
+ mk.give(launcher, item, owns=owned)
```
